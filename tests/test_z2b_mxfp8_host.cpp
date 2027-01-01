// tests/test_z2b_mxfp8_host.cpp — Host unit & fail-closed tests for ds41::z2b (Z2B-MXFP8)

#include "ds41_z2b_mxfp8.hpp"
#include "ds41_z2b_runtime_bridge.cuh"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

using namespace ds41::z2b;

namespace {

int g_failures = 0;

#define CHECK(cond, msg)                                                                  \
    do {                                                                                  \
        if (!(cond)) {                                                                    \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));        \
            ++g_failures;                                                                 \
        }                                                                                 \
    } while (0)

// Software E4M3 quantization matching IEEE FP8 E4M3FN (s:1, e:4 bias=7, m:3, max=448)
uint8_t float_to_e4m3_sw(float x) {
    const uint8_t sign = (x < 0.0f) ? 0x80u : 0x00u;
    float ax = std::fabs(x);
    if (ax >= 448.0f) return static_cast<uint8_t>(sign | 0x7Eu);
    if (ax == 0.0f) return sign;
    // Subnormal: e=0, value = m * 2^-9 (m in 0..7)
    if (ax < (1.0f / 64.0f)) {
        int m = static_cast<int>(std::nearbyint(ax * 512.0f));
        if (m <= 0) return sign;
        if (m >= 8) return static_cast<uint8_t>(sign | 0x08u);  // smallest normal e=1, m=0
        return static_cast<uint8_t>(sign | static_cast<uint8_t>(m));
    }
    int e_unb = 0;
    float mant = std::frexp(ax, &e_unb);  // ax = mant * 2^e_unb, mant in [0.5, 1)
    int e = e_unb - 1 + 7;                // biased exponent
    float frac = (mant * 2.0f - 1.0f) * 8.0f;
    int m = static_cast<int>(std::nearbyint(frac));
    if (m >= 8) {
        m = 0;
        e += 1;
    }
    if (e >= 15 && m >= 7) {
        e = 15;
        m = 6;  // 0x7E = 448 (0x7F is NaN)
    }
    if (e <= 0) return sign;
    return static_cast<uint8_t>(sign | (static_cast<uint8_t>(e) << 3u) | static_cast<uint8_t>(m));
}

uint8_t ue8m0_from_amax_sw(float amax) {
    float raw = std::fmax(amax, 1e-4f) * (1.0f / 448.0f);
    uint32_t bits = 0u;
    std::memcpy(&bits, &raw, sizeof(bits));
    uint32_t exp  = (bits >> 23u) & 0xFFu;
    uint32_t mant = bits & 0x7FFFFFu;
    if (mant != 0u && exp < 254u) exp += 1u;
    if (exp == 0u) exp = 1u;
    return static_cast<uint8_t>(exp);
}

// Generate realistic DeepSeek-V4.1-Flash-1214 FP8 weights (~81% byte entropy) with block-32x32 UE8M0 scales.
void gen_realistic_fp8_block32x32(
    uint32_t N, uint32_t K, uint64_t seed,
    std::vector<uint8_t>& w_out, std::vector<uint8_t>& s_out
) {
    std::mt19937_64 rng(seed);
    std::normal_distribution<float> nd(0.0f, 0.04f);
    w_out.assign(static_cast<size_t>(N) * K, 0u);
    const uint32_t nb = N >> 5u;
    const uint32_t kb = K >> 5u;
    s_out.assign(static_cast<size_t>(nb) * kb, 127u);

    float tile[32][32];
    for (uint32_t r = 0u; r < nb; ++r) {
        for (uint32_t c = 0u; c < kb; ++c) {
            float amax = 0.0f;
            for (uint32_t i = 0u; i < 32u; ++i) {
                for (uint32_t j = 0u; j < 32u; ++j) {
                    const float v = nd(rng);
                    tile[i][j] = v;
                    const float av = std::fabs(v);
                    if (av > amax) amax = av;
                }
            }
            const uint8_t sc = ue8m0_from_amax_sw(amax);
            s_out[static_cast<size_t>(r) * kb + c] = sc;
            const uint32_t inv_bits = ((sc >= 254u) ? 1u : (254u - sc)) << 23u;
            float inv_s = 1.0f;
            std::memcpy(&inv_s, &inv_bits, sizeof(inv_s));
            for (uint32_t i = 0u; i < 32u; ++i) {
                uint8_t* dst = w_out.data() + static_cast<size_t>(r * 32u + i) * K + static_cast<size_t>(c) * 32u;
                for (uint32_t j = 0u; j < 32u; ++j) {
                    dst[j] = float_to_e4m3_sw(tile[i][j] * inv_s);
                }
            }
        }
    }
}

double byte_entropy_ratio(const std::vector<uint8_t>& data) {
    uint64_t hist[256] = {};
    for (uint8_t b : data) hist[b]++;
    double h = 0.0;
    const double inv = 1.0 / static_cast<double>(data.size());
    for (uint64_t c : hist) {
        if (c > 0u) {
            const double p = static_cast<double>(c) * inv;
            h -= p * std::log2(p);
        }
    }
    return h / 8.0;
}

// Host emulation of the GPU PRISM decoder path (validates lane_decode_prism + group_panels + WEFT!).
bool decode_via_prism_emu(const uint8_t* blob, size_t size, std::vector<uint8_t>& w_out) {
    if (!validate_blob(blob, size)) return false;
    Z2bHeader h{};
    std::memcpy(&h, blob, sizeof(h));
    const Z2bView v = make_view(blob, h);
    const uint32_t num_r8 = h.N >> 3u;
    const uint32_t P      = h.K >> 6u;
    w_out.assign(static_cast<size_t>(h.N) * h.K, 0u);

    for (uint32_t r8 = 0u; r8 < num_r8; ++r8) {
        for (uint32_t g_in = 0u; g_in < kGroupsPerRowTile; ++g_in) {
            uint32_t p0 = 0u, p1 = 0u;
            group_panels(P, g_in, p0, p1);
            if (p0 >= p1) continue;
            const uint32_t grp = r8 * kGroupsPerRowTile + g_in;
            const uint32_t b0  = v.boff[grp];
            const uint32_t b1  = v.boff[grp + 1u];
            const uint32_t n   = b1 - b0;
            std::vector<uint32_t> sm(static_cast<size_t>(n) + 3u, 0u);
            if (n > 0u) std::memcpy(sm.data(), v.esc + b0, static_cast<size_t>(n) * sizeof(uint32_t));
            uint32_t cur = 0u;
            for (uint32_t p = p0; p < p1; ++p) {
                uint32_t px[32], py[32], cc[32], cnt[32];
                for (uint32_t l = 0u; l < 32u; ++l) {
                    detail::read_panel_lane(v.panels, P, h.panel_layout, r8, p, l, px[l], py[l], cc[l]);
                    cnt[l] = esc_count(cc[l]);
                }
                uint32_t pre = 0u;
                for (uint32_t l = 0u; l < 32u; ++l) {
                    const uint32_t pos = cur + 4u * pre;
                    pre += cnt[l];
                    const uint32_t qi = pos >> 5u;
                    const uint32_t lo = funnel_r(sm[qi], sm[qi + 1u], pos & 31u);
                    const uint32_t hi = funnel_r(sm[qi + 1u], sm[qi + 2u], pos & 31u);
                    const Words4 w4 = lane_decode_prism(px[l], py[l], cc[l], lo, hi, h.t0);
                    uint8_t bytes16[16];
                    std::memcpy(bytes16 +  0, &w4.x, 4);
                    std::memcpy(bytes16 +  4, &w4.y, 4);
                    std::memcpy(bytes16 +  8, &w4.z, 4);
                    std::memcpy(bytes16 + 12, &w4.w, 4);
                    detail::store_lane16_rowmajor(w_out.data(), h.K, r8, p, l, bytes16);
                }
                cur += 4u * pre;
            }
        }
    }
    return true;
}

void test_realistic_shapes() {
    struct Shape {
        const char* name;
        uint32_t N;
        uint32_t K;
    };
    const Shape shapes[] = {
        {"edge_32x64",       32u,   64u},
        {"edge_32x192",      32u,  192u},
        {"edge_32x576",      32u,  576u},
        {"shared_w2_small", 256u,  576u},
        {"shared_w1",       576u, 5120u},
        {"wq_a_wkv_shard",  448u, 5120u},
        {"wq_a_wkv_full",  1792u, 5120u},
        {"idx_wq_b_slice",  512u, 1280u},
        {"wo_a_grp",       1024u, 4096u},
        {"wo_b_slice",     1024u, 2048u},
        {"wq_b_slice",     1024u, 1280u},
    };

    for (size_t si = 0u; si < sizeof(shapes) / sizeof(shapes[0]); ++si) {
        const auto& sh = shapes[si];
        std::vector<uint8_t> w, s;
        gen_realistic_fp8_block32x32(sh.N, sh.K, 1000u + si, w, s);
        const double ent = byte_entropy_ratio(w);

        for (int weft = 0; weft <= 1; ++weft) {
            Z2bEncodeOptions opts;
            opts.threads               = 4u;
            opts.max_size_ratio        = 0.96;
            opts.weft_interleave       = (weft == 1);
            opts.verify_host_roundtrip = true;

            Z2bBlob blob;
            const bool ok = encode_mxfp8(w.data(), s.data(), sh.N, sh.K, ScaleMode::Block32x32Raw8, opts, blob);
            CHECK(ok, "encode_mxfp8 realistic failed");
            if (sh.N >= 256u) {
                CHECK(blob.compressed, "realistic Gaussian FP8 should compress below 0.96");
                CHECK(blob.stats.bits_per_weight < 7.6, "realistic Gaussian FP8 should be < 7.6 b/w");
            }
            if (blob.compressed) {
                CHECK(validate_blob(blob.bytes.data(), blob.bytes.size()), "validate_blob failed");
                size_t first_diff = 0u;
                CHECK(verify_roundtrip_host(blob.bytes.data(), blob.bytes.size(), w.data(), s.data(), 4u, &first_diff),
                      "verify_roundtrip_host failed");
                std::vector<uint8_t> w_prism;
                CHECK(decode_via_prism_emu(blob.bytes.data(), blob.bytes.size(), w_prism), "PRISM emu failed");
                CHECK(w_prism == w, "PRISM emu mismatch vs raw W_fp8!");
            }
        }
        if (si == 4u || si == 8u || si == 9u || si == 10u) {
            Z2bEncodeOptions opts;
            opts.threads = 4u;
            opts.max_size_ratio = 0.0;
            Z2bBlob b;
            encode_mxfp8(w.data(), s.data(), sh.N, sh.K, ScaleMode::Block32x32Raw8, opts, b);
            std::printf("  [host] %-16s (%4ux%-4u) ent=%.1f%% -> %.3f b/w (ratio=%.4f, esc=%.1f%%, max_grp=%u, max_rt=%u)\n",
                        sh.name, sh.N, sh.K, ent * 100.0, b.stats.bits_per_weight, b.stats.size_ratio,
                        100.0 * double(b.stats.n_esc) / double(b.stats.weights),
                        b.stats.max_group_words, b.stats.max_rowtile_words);
        }
    }
}

void test_adaptive_skip_and_edge_distributions() {
    // 1. Uniform random bytes (~100% entropy) => ~9.25 b/w => MUST be adaptively skipped at 0.96
    const uint32_t N = 256u, K = 512u;
    std::mt19937_64 rng(42u);
    std::vector<uint8_t> w(static_cast<size_t>(N) * K);
    for (uint8_t& b : w) b = static_cast<uint8_t>(rng() & 0xFFu);
    std::vector<uint8_t> s((N >> 5u) * (K >> 5u), 127u);

    Z2bEncodeOptions opts;
    opts.threads        = 4u;
    opts.max_size_ratio = 0.96;
    Z2bBlob skipped;
    CHECK(encode_mxfp8(w.data(), s.data(), N, K, ScaleMode::Block32x32Raw8, opts, skipped), "uniform encode call");
    CHECK(!skipped.compressed && skipped.stats.skipped_due_to_ratio, "uniform random MUST trigger adaptive skip");
    CHECK(skipped.bytes.empty(), "skipped blob should not allocate payload bytes");

    // 2. Forced encode of uniform random (high escape rate ~81.25%) MUST still round-trip 0 diffs!
    opts.max_size_ratio        = 0.0;
    opts.verify_host_roundtrip = true;
    Z2bBlob forced;
    CHECK(encode_mxfp8(w.data(), s.data(), N, K, ScaleMode::Block32x32Raw8, opts, forced), "forced uniform encode");
    CHECK(forced.compressed, "forced encode must compress");
    std::vector<uint8_t> w_prism;
    CHECK(decode_via_prism_emu(forced.bytes.data(), forced.bytes.size(), w_prism) && w_prism == w,
          "forced uniform PRISM round-trip");

    // 3. All zeros (0 escapes!)
    std::fill(w.begin(), w.end(), 0u);
    Z2bBlob zeros;
    CHECK(encode_mxfp8(w.data(), s.data(), N, K, ScaleMode::Block32x32Raw8, opts, zeros), "all-zero encode");
    CHECK(zeros.hdr.n_esc == 0u && zeros.hdr.esc_words == 0u, "all-zero must have 0 escapes");
    CHECK(decode_via_prism_emu(zeros.bytes.data(), zeros.bytes.size(), w_prism) && w_prism == w, "all-zero PRISM");

    // 4. Adversarial 100%-escape group: first 3 rows have exponents 0,1,2, remaining rows have exponents 3..15!
    //    Ensures entire row-tiles have 100% escape (all 16 bytes/lane escape -> base=12 in word 3!).
    for (uint32_t r = 0u; r < N; ++r) {
        for (uint32_t c = 0u; c < K; ++c) {
            uint8_t e;
            if (r < 192u) {
                e = static_cast<uint8_t>(c % 3u);  // dominates global histogram -> top-3 = {0,1,2}
            } else {
                e = static_cast<uint8_t>(3u + ((r * 7u + c * 13u) % 13u));  // 100% ESC in rows 192..255!
            }
            const uint8_t sign = static_cast<uint8_t>(((r + c) & 1u) << 7u);
            const uint8_t mant = static_cast<uint8_t>((r * 3u + c) & 7u);
            w[static_cast<size_t>(r) * K + c] = static_cast<uint8_t>(sign | (e << 3u) | mant);
        }
    }
    Z2bBlob adv;
    CHECK(encode_mxfp8(w.data(), s.data(), N, K, ScaleMode::Block32x32Raw8, opts, adv), "100%-esc tile encode");
    CHECK(adv.hdr.max_group_words == max_group_panels(K >> 6u) * 64u, "100%-esc group words exact");
    CHECK(decode_via_prism_emu(adv.bytes.data(), adv.bytes.size(), w_prism) && w_prism == w,
          "100%-esc tile PRISM round-trip");
}

void test_per_row_scales_and_delta4() {
    const uint32_t N = 16u, K = 128u;
    std::vector<uint8_t> w(N * K);
    for (size_t i = 0u; i < w.size(); ++i) w[i] = static_cast<uint8_t>((i * 29u) & 0x7Fu);

    // Fits DELTA4 (range <= 15, max <= 254)
    std::vector<uint8_t> s_d4(N * (K >> 5u));
    for (uint32_t r = 0u; r < N; ++r) {
        for (uint32_t kb = 0u; kb < (K >> 5u); ++kb) {
            s_d4[r * (K >> 5u) + kb] = static_cast<uint8_t>(110u + (r % 10u) + (kb * 3u));
        }
    }
    Z2bEncodeOptions opts;
    opts.max_size_ratio = 0.0;
    opts.verify_host_roundtrip = true;
    Z2bBlob b_d4;
    CHECK(encode_mxfp8(w.data(), s_d4.data(), N, K, ScaleMode::PerRowBlock32Raw8, opts, b_d4), "delta4 encode");
    CHECK(b_d4.hdr.scale_mode == static_cast<uint32_t>(ScaleMode::PerRowBlock32Delta4), "expected Delta4 mode");

    // Range > 15 => must fall back to PerRowBlock32Raw8
    std::vector<uint8_t> s_wide = s_d4;
    s_wide[3] = 200u;
    Z2bBlob b_raw;
    CHECK(encode_mxfp8(w.data(), s_wide.data(), N, K, ScaleMode::PerRowBlock32Raw8, opts, b_raw), "raw8 fallback");
    CHECK(b_raw.hdr.scale_mode == static_cast<uint32_t>(ScaleMode::PerRowBlock32Raw8), "expected Raw8 fallback");

    // Max == 255 (UE8M0 NaN) => must fall back to PerRowBlock32Raw8
    std::vector<uint8_t> s_255(N * (K >> 5u), 255u);
    Z2bBlob b_255;
    CHECK(encode_mxfp8(w.data(), s_255.data(), N, K, ScaleMode::PerRowBlock32Raw8, opts, b_255), "255 fallback");
    CHECK(b_255.hdr.scale_mode == static_cast<uint32_t>(ScaleMode::PerRowBlock32Raw8), "255 must stay Raw8");
}

void test_multithread_determinism() {
    const uint32_t N = 512u, K = 1280u;
    std::vector<uint8_t> w, s;
    gen_realistic_fp8_block32x32(N, K, 777u, w, s);
    Z2bEncodeOptions o1, o4;
    o1.threads = 1u; o1.max_size_ratio = 0.0;
    o4.threads = 4u; o4.max_size_ratio = 0.0;
    Z2bBlob b1, b4;
    CHECK(encode_mxfp8(w.data(), s.data(), N, K, ScaleMode::Block32x32Raw8, o1, b1), "1-thread encode");
    CHECK(encode_mxfp8(w.data(), s.data(), N, K, ScaleMode::Block32x32Raw8, o4, b4), "4-thread encode");
    CHECK(b1.bytes == b4.bytes, "1-thread vs 4-thread blobs must be bit-identical");
}

void test_fail_closed_corruption() {
    const uint32_t N = 64u, K = 256u;
    std::vector<uint8_t> w, s;
    gen_realistic_fp8_block32x32(N, K, 999u, w, s);

    Z2bEncodeOptions opts;
    opts.threads = 2u;
    opts.max_size_ratio = 0.0;
    Z2bBlob base;
    CHECK(encode_mxfp8(w.data(), s.data(), N, K, ScaleMode::Block32x32Raw8, opts, base), "base encode");
    CHECK(validate_blob(base.bytes.data(), base.bytes.size()), "base valid");

    const Z2bLayout L = compute_layout(base.hdr);
    std::vector<uint8_t> w_dec(w.size()), s_dec(s.size());

    // 1. Bad magic
    {
        auto c = base.bytes;
        c[0] ^= 1u;
        CHECK(!validate_blob(c.data(), c.size()), "bad magic must fail");
        CHECK(!decode_mxfp8_host(c.data(), c.size(), w_dec.data(), s_dec.data(), 1u), "decode bad magic must fail");
    }
    // 2. Bad version
    {
        auto c = base.bytes;
        Z2bHeader h = base.hdr;
        h.version = 99u;
        std::memcpy(c.data(), &h, sizeof(h));
        CHECK(!validate_blob(c.data(), c.size()), "bad version must fail");
    }
    // 3. Non-zero reserved field
    {
        auto c = base.bytes;
        Z2bHeader h = base.hdr;
        h.reserved[2] = 1u;
        std::memcpy(c.data(), &h, sizeof(h));
        CHECK(!validate_blob(c.data(), c.size()), "non-zero reserved must fail");
    }
    // 4. Invalid t0 (exponent >= 16 or byte 3 non-zero)
    {
        auto c = base.bytes;
        Z2bHeader h = base.hdr;
        h.t0 |= 0x10u;
        std::memcpy(c.data(), &h, sizeof(h));
        CHECK(!validate_blob(c.data(), c.size()), "invalid t0 low nibble must fail");
        h.t0 = base.hdr.t0 | 0x01000000u;
        std::memcpy(c.data(), &h, sizeof(h));
        CHECK(!validate_blob(c.data(), c.size()), "non-zero t0 byte 3 must fail");
    }
    // 5. Truncated size
    {
        CHECK(!validate_blob(base.bytes.data(), base.bytes.size() - 1u), "truncated blob must fail");
        CHECK(!validate_blob(base.bytes.data(), sizeof(Z2bHeader) - 1u), "short header must fail");
    }
    // 6. boff[0] != 0
    {
        auto c = base.bytes;
        uint32_t* boff = reinterpret_cast<uint32_t*>(c.data() + L.off_boff);
        boff[0] = 1u;
        CHECK(!validate_blob(c.data(), c.size()), "boff[0] != 0 must fail");
    }
    // 7. Non-monotonic boff / wrong boff[ngroups]
    {
        auto c = base.bytes;
        uint32_t* boff = reinterpret_cast<uint32_t*>(c.data() + L.off_boff);
        boff[L.ngroups] += 1u;
        CHECK(!validate_blob(c.data(), c.size()), "boff[ngroups] != esc_words must fail");
    }
    // 8. Corrupted plane1 word causing ESC count mismatch (stream overrun/underrun)
    {
        auto c = base.bytes;
        uint32_t* panels = reinterpret_cast<uint32_t*>(c.data() + L.off_panels);
        // Flip every 2-bit code in panel 0/1 lane 0 plane1 so ESC count changes dramatically
        panels[kPairPlane1WordOff] ^= 0xFFFFFFFFu;
        CHECK(!validate_blob(c.data(), c.size()), "corrupt plane1 ESC mismatch must fail");
    }
    // 9. Wrong n_esc / max_group_words / max_rowtile_words
    {
        auto c = base.bytes;
        Z2bHeader h = base.hdr;
        h.n_esc += 1u;
        std::memcpy(c.data(), &h, sizeof(h));
        CHECK(!validate_blob(c.data(), c.size()), "wrong n_esc must fail");
        h = base.hdr;
        h.max_group_words += 1u;
        std::memcpy(c.data(), &h, sizeof(h));
        CHECK(!validate_blob(c.data(), c.size()), "wrong max_group_words must fail");
        h = base.hdr;
        h.max_rowtile_words += 1u;
        std::memcpy(c.data(), &h, sizeof(h));
        CHECK(!validate_blob(c.data(), c.size()), "wrong max_rowtile_words must fail");
    }
    // 10. DELTA4 wrap attack (rbase + delta > 254)
    {
        std::vector<uint8_t> s_pr(N * (K >> 5u), 240u);
        s_pr[1] = 250u;
        Z2bBlob bd4;
        CHECK(encode_mxfp8(w.data(), s_pr.data(), N, K, ScaleMode::PerRowBlock32Raw8, opts, bd4), "d4 base");
        CHECK(bd4.hdr.scale_mode == static_cast<uint32_t>(ScaleMode::PerRowBlock32Delta4), "is d4");
        const Z2bLayout Ld4 = compute_layout(bd4.hdr);
        auto c = bd4.bytes;
        c[Ld4.off_rbase] = 248u;  // 248 + 10 = 258 > 254!
        CHECK(!validate_blob(c.data(), c.size()), "DELTA4 overflow > 254 must fail");
    }
}

void test_runtime_bridge_policy() {
    // 1. selective policy (`all_dense = false`, DS41_Z2B_ALL_DENSE=0)
    CHECK(!should_dispatch_decode(Z2bMatrixKind::WoB, 0u,  5120u, 2048u, false), "wo_b M=0 rejected");
    CHECK( should_dispatch_decode(Z2bMatrixKind::WoB, 1u,  5120u, 2048u, false), "wo_b M=1 active");
    CHECK( should_dispatch_decode(Z2bMatrixKind::WoB, 6u,  5120u, 2048u, false), "wo_b M=6 active");
    CHECK( should_dispatch_decode(Z2bMatrixKind::WoB, 16u, 5120u, 2048u, false), "wo_b M=16 active");
    CHECK( should_dispatch_decode(Z2bMatrixKind::WoB, 48u, 5120u, 2048u, false), "wo_b M=48 active");
    CHECK( should_dispatch_decode(Z2bMatrixKind::WoB, 49u, 5120u, 2048u, false), "wo_b M=49 active (T_M=4)");
    CHECK( should_dispatch_decode(Z2bMatrixKind::WoB, 64u, 5120u, 2048u, false), "wo_b M=64 active (T_M=4)");
    CHECK(!should_dispatch_decode(Z2bMatrixKind::WoB, 65u, 5120u, 2048u, false), "wo_b M=65 rejected");
    CHECK(!should_dispatch_decode(Z2bMatrixKind::WoB, 6u,  2048u, 2048u, false), "wo_b small N rejected");

    CHECK(!should_dispatch_decode(Z2bMatrixKind::SharedW2, 1u,  5120u, 576u, false), "sel shared_w2 M=1 rejected");
    CHECK(!should_dispatch_decode(Z2bMatrixKind::SharedW2, 6u,  5120u, 576u, false), "sel shared_w2 M=6 rejected");
    CHECK(!should_dispatch_decode(Z2bMatrixKind::SharedW2, 16u, 5120u, 576u, false), "sel shared_w2 M=16 rejected");
    CHECK( should_dispatch_decode(Z2bMatrixKind::SharedW2, 17u, 5120u, 576u, false), "sel shared_w2 M=17 active");
    CHECK( should_dispatch_decode(Z2bMatrixKind::SharedW2, 48u, 5120u, 576u, false), "sel shared_w2 M=48 active");
    CHECK( should_dispatch_decode(Z2bMatrixKind::SharedW2, 49u, 5120u, 576u, false), "sel shared_w2 M=49 active (T_M=4)");
    CHECK( should_dispatch_decode(Z2bMatrixKind::SharedW2, 64u, 5120u, 576u, false), "sel shared_w2 M=64 active (T_M=4)");
    CHECK(!should_dispatch_decode(Z2bMatrixKind::SharedW2, 65u, 5120u, 576u, false), "sel shared_w2 M=65 rejected");

    CHECK(!should_dispatch_decode(Z2bMatrixKind::IdxWqB, 16u, 4096u, 1280u, false), "sel idx_wq_b M=16 rejected");
    CHECK(!should_dispatch_decode(Z2bMatrixKind::IdxWqB, 32u, 4096u, 1280u, false), "sel idx_wq_b M=32 rejected");
    CHECK( should_dispatch_decode(Z2bMatrixKind::IdxWqB, 33u, 4096u, 1280u, false), "sel idx_wq_b M=33 active");
    CHECK( should_dispatch_decode(Z2bMatrixKind::IdxWqB, 48u, 4096u, 1280u, false), "sel idx_wq_b M=48 active");
    CHECK( should_dispatch_decode(Z2bMatrixKind::IdxWqB, 49u, 4096u, 1280u, false), "sel idx_wq_b M=49 active (T_M=4)");
    CHECK( should_dispatch_decode(Z2bMatrixKind::IdxWqB, 64u, 4096u, 1280u, false), "sel idx_wq_b M=64 active (T_M=4)");
    CHECK(!should_dispatch_decode(Z2bMatrixKind::IdxWqB, 65u, 4096u, 1280u, false), "sel idx_wq_b M=65 rejected");

    CHECK(!should_dispatch_decode(Z2bMatrixKind::WqB, 6u, 8192u, 1280u, false), "sel wq_b rejected");
    CHECK(!should_dispatch_decode(Z2bMatrixKind::WoA, 6u, 2048u, 4096u, false), "sel wo_a rejected");

    // 2. ALL_DENSE policy (`all_dense = true`, default DS41_Z2B_ALL_DENSE=1)
    CHECK( should_dispatch_decode(Z2bMatrixKind::WoB,      1u,  5120u, 2048u, true), "all wo_b M=1 active");
    CHECK( should_dispatch_decode(Z2bMatrixKind::WoB,      48u, 5120u, 2048u, true), "all wo_b M=48 active");
    CHECK( should_dispatch_decode(Z2bMatrixKind::WoB,      49u, 5120u, 2048u, true), "all wo_b M=49 active (T_M=4)");
    CHECK( should_dispatch_decode(Z2bMatrixKind::WoB,      64u, 5120u, 2048u, true), "all wo_b M=64 active (T_M=4)");
    CHECK(!should_dispatch_decode(Z2bMatrixKind::WoB,      65u, 5120u, 2048u, true), "all wo_b M=65 rejected");
    CHECK( should_dispatch_decode(Z2bMatrixKind::WqB,      1u,  8192u, 1280u, true), "all wq_b M=1 active");
    CHECK( should_dispatch_decode(Z2bMatrixKind::WqB,      6u,  8192u, 1280u, true), "all wq_b M=6 active");
    CHECK( should_dispatch_decode(Z2bMatrixKind::WqB,      16u, 8192u, 1280u, true), "all wq_b M=16 active");
    CHECK( should_dispatch_decode(Z2bMatrixKind::WqB,      48u, 8192u, 1280u, true), "all wq_b M=48 active");
    CHECK(!should_dispatch_decode(Z2bMatrixKind::WqB,      49u, 8192u, 1280u, true), "all wq_b M=49 rejected");
    CHECK( should_dispatch_decode(Z2bMatrixKind::WoA,      1u,  2048u, 4096u, true), "all wo_a M=1 active");
    CHECK( should_dispatch_decode(Z2bMatrixKind::WoA,      6u,  2048u, 4096u, true), "all wo_a M=6 active");
    CHECK( should_dispatch_decode(Z2bMatrixKind::WoA,      16u, 2048u, 4096u, true), "all wo_a M=16 active");
    CHECK( should_dispatch_decode(Z2bMatrixKind::WoA,      17u, 2048u, 4096u, true), "all wo_a M=17 active (Pass 20C)");
    CHECK( should_dispatch_decode(Z2bMatrixKind::WoA,      48u, 2048u, 4096u, true), "all wo_a M=48 active (Pass 20C)");
    CHECK(!should_dispatch_decode(Z2bMatrixKind::WoA,      49u, 2048u, 4096u, true), "all wo_a M=49 rejected");
    CHECK( should_dispatch_decode(Z2bMatrixKind::SharedW2, 1u,  5120u, 576u,  true), "all shared_w2 M=1 active");
    CHECK( should_dispatch_decode(Z2bMatrixKind::SharedW2, 6u,  5120u, 576u,  true), "all shared_w2 M=6 active");
    CHECK( should_dispatch_decode(Z2bMatrixKind::SharedW2, 16u, 5120u, 576u,  true), "all shared_w2 M=16 active");
    CHECK( should_dispatch_decode(Z2bMatrixKind::SharedW2, 48u, 5120u, 576u,  true), "all shared_w2 M=48 active");
    CHECK( should_dispatch_decode(Z2bMatrixKind::SharedW2, 49u, 5120u, 576u,  true), "all shared_w2 M=49 active (T_M=4)");
    CHECK( should_dispatch_decode(Z2bMatrixKind::SharedW2, 64u, 5120u, 576u,  true), "all shared_w2 M=64 active (T_M=4)");
    CHECK(!should_dispatch_decode(Z2bMatrixKind::SharedW2, 65u, 5120u, 576u,  true), "all shared_w2 M=65 rejected");
    CHECK( should_dispatch_decode(Z2bMatrixKind::IdxWqB,   1u,  4096u, 1280u, true), "all idx_wq_b M=1 active");
    CHECK( should_dispatch_decode(Z2bMatrixKind::IdxWqB,   16u, 4096u, 1280u, true), "all idx_wq_b M=16 active");
    CHECK( should_dispatch_decode(Z2bMatrixKind::IdxWqB,   48u, 4096u, 1280u, true), "all idx_wq_b M=48 active");
    CHECK( should_dispatch_decode(Z2bMatrixKind::IdxWqB,   49u, 4096u, 1280u, true), "all idx_wq_b M=49 active (T_M=4)");
    CHECK( should_dispatch_decode(Z2bMatrixKind::IdxWqB,   64u, 4096u, 1280u, true), "all idx_wq_b M=64 active (T_M=4)");
    CHECK(!should_dispatch_decode(Z2bMatrixKind::IdxWqB,   65u, 4096u, 1280u, true), "all idx_wq_b M=65 rejected");

    // 2b. Default production combination (`all_dense = true, selective = true`):
    //     wo_b, shared_w2, idx_wq_b stay active through M=64; wq_b and wo_a stay excluded.
    CHECK( should_dispatch_decode(Z2bMatrixKind::WoB,      64u, 5120u, 2048u, true, true), "prod selective wo_b M=64 active");
    CHECK( should_dispatch_decode(Z2bMatrixKind::SharedW2, 64u, 5120u, 576u,  true, true), "prod selective shared_w2 M=64 active");
    CHECK( should_dispatch_decode(Z2bMatrixKind::IdxWqB,   64u, 4096u, 1280u, true, true), "prod selective idx_wq_b M=64 active");
    CHECK(!should_dispatch_decode(Z2bMatrixKind::WqB,      48u, 8192u, 1280u, true, true), "prod selective wq_b excluded");
    CHECK(!should_dispatch_decode(Z2bMatrixKind::WoA,      48u, 2048u, 4096u, true, true), "prod selective wo_a excluded");

    // 3. RAM floor guard (8192 MiB floor + 256 MiB headroom)
    CHECK( ram_budget_allows(15360ULL, 580ULL,  8192ULL, 256ULL), "15 GiB easily fits 580 MiB selective Z2B");
    CHECK( ram_budget_allows(14848ULL, 1189ULL, 8192ULL, 256ULL), "14.5 GiB easily fits 1189 MiB ALL_DENSE Z2B");
    CHECK( ram_budget_allows(9028ULL,  580ULL,  8192ULL, 256ULL), "exact boundary fits");
    CHECK(!ram_budget_allows(9027ULL,  580ULL,  8192ULL, 256ULL), "1 MiB below floor+margin rejected");
    CHECK(!ram_budget_allows(8192ULL,  1ULL,    8192ULL, 256ULL), "at floor rejected");
    CHECK(!ram_budget_allows(0ULL,     1ULL,    8192ULL, 256ULL), "0 avail (unreadable meminfo) fails closed");
    CHECK(!ram_budget_allows(15360ULL, ~0ULL,   8192ULL, 256ULL), "overflow need_mib fails closed");

    // 4. Matrix kind / staging direction labels and slow-staging diagnostics
    CHECK(std::strcmp(matrix_kind_name(Z2bMatrixKind::WoB),      "wo_b")      == 0, "kind name wo_b");
    CHECK(std::strcmp(matrix_kind_name(Z2bMatrixKind::SharedW2), "shared_w2") == 0, "kind name shared_w2");
    CHECK(std::strcmp(matrix_kind_name(Z2bMatrixKind::IdxWqB),   "idx_wq_b")  == 0, "kind name idx_wq_b");
    CHECK(std::strcmp(matrix_kind_name(Z2bMatrixKind::WqB),      "wq_b")      == 0, "kind name wq_b");
    CHECK(std::strcmp(matrix_kind_name(Z2bMatrixKind::WoA),      "wo_a")      == 0, "kind name wo_a");
    CHECK(std::strcmp(matrix_kind_name(static_cast<Z2bMatrixKind>(99u)), "unknown") == 0, "kind name unknown");
    CHECK(std::strcmp(staging_dir_name(true),  "H2D+D2H") == 0, "dir H2D+D2H");
    CHECK(std::strcmp(staging_dir_name(false), "D2H")     == 0, "dir D2H");

    Z2bBridgeStats st{};
    CHECK(!record_staging_sample(st, 12.5),  "12.5 ms is not slow");
    CHECK(!record_staging_sample(st, 499.9), "499.9 ms is not slow");
    CHECK(st.slow_staging_calls == 0u, "still 0 slow staging calls");
    CHECK(std::fabs(st.max_staging_ms - 499.9) < 1e-9, "max_staging_ms tracks 499.9");
    CHECK( record_staging_sample(st, 500.0), "500.0 ms triggers slow staging threshold");
    CHECK( record_staging_sample(st, 5610.2), "5610.2 ms triggers slow staging threshold");
    CHECK(!record_staging_sample(st, -1.0),  "negative elapsed clamped cleanly");
    CHECK(st.slow_staging_calls == 2u, "2 slow staging calls recorded");
    CHECK(std::fabs(st.max_staging_ms - 5610.2) < 1e-9, "max_staging_ms tracks 5610.2");
    CHECK(std::fabs(st.staging_ms - (12.5 + 499.9 + 500.0 + 5610.2)) < 1e-6, "staging_ms sum accurate");

    char log_buf[256];
    const int n = format_slow_staging_log(log_buf, sizeof(log_buf), 1, 27, Z2bMatrixKind::WqB,
                                          true, false, 20971520u, 1234.56);
    CHECK(n > 0 && static_cast<size_t>(n) < sizeof(log_buf), "slow staging log fits buffer");
    CHECK(std::strcmp(log_buf,
                      "[ds41_z2b] rank=1 slow dense staging transfer: layer=27 kind=wq_b dir=H2D+D2H strided=0 bytes=20971520 elapsed_ms=1234.6") == 0,
          "slow staging log exact format");
    format_slow_staging_log(log_buf, sizeof(log_buf), 0, 5, Z2bMatrixKind::WoB,
                            false, true, 10485760u, 600.0);
    CHECK(std::strcmp(log_buf,
                      "[ds41_z2b] rank=0 slow dense staging transfer: layer=5 kind=wo_b dir=D2H strided=1 bytes=10485760 elapsed_ms=600.0") == 0,
          "slow staging D2H strided format");
}

// Reference model of hardware PTX scale_vec::1X byte_id selector (BID in [0, 3])
template <uint16_t BID>
uint8_t ptx_byte_id_select(uint32_t packed) {
    static_assert(BID < 4, "BID must be in [0, 3]");
    return static_cast<uint8_t>((packed >> (8u * BID)) & 0xFFu);
}

void test_mma_byte_id_selectors() {
    // 1. Exhaustive bijection across all J in {0, 1, 2, 3} and all 256 byte values
    //    with asymmetric non-zero neighbors in every other byte lane.
    for (uint32_t v = 0u; v < 256u; ++v) {
        const uint8_t n0 = static_cast<uint8_t>((v * 37u + 13u) & 0xFFu);
        const uint8_t n1 = static_cast<uint8_t>((v * 73u + 91u) & 0xFFu);
        const uint8_t n2 = static_cast<uint8_t>((v * 131u + 211u) & 0xFFu);
        const uint32_t p0 = (static_cast<uint32_t>(v) << 0u)  | (static_cast<uint32_t>(n0) << 8u) |
                            (static_cast<uint32_t>(n1) << 16u) | (static_cast<uint32_t>(n2) << 24u);
        const uint32_t p1 = (static_cast<uint32_t>(n0) << 0u) | (static_cast<uint32_t>(v) << 8u)  |
                            (static_cast<uint32_t>(n1) << 16u) | (static_cast<uint32_t>(n2) << 24u);
        const uint32_t p2 = (static_cast<uint32_t>(n0) << 0u) | (static_cast<uint32_t>(n1) << 8u) |
                            (static_cast<uint32_t>(v) << 16u)  | (static_cast<uint32_t>(n2) << 24u);
        const uint32_t p3 = (static_cast<uint32_t>(n0) << 0u) | (static_cast<uint32_t>(n1) << 8u) |
                            (static_cast<uint32_t>(n2) << 16u) | (static_cast<uint32_t>(v) << 24u);

        CHECK(ptx_byte_id_select<0>(p0) == static_cast<uint8_t>((p0 >> 0u) & 255u) &&
                  ptx_byte_id_select<0>(p0) == static_cast<uint8_t>(v),
              "byte_id<0> mismatch");
        CHECK(ptx_byte_id_select<1>(p1) == static_cast<uint8_t>((p1 >> 8u) & 255u) &&
                  ptx_byte_id_select<1>(p1) == static_cast<uint8_t>(v),
              "byte_id<1> mismatch");
        CHECK(ptx_byte_id_select<2>(p2) == static_cast<uint8_t>((p2 >> 16u) & 255u) &&
                  ptx_byte_id_select<2>(p2) == static_cast<uint8_t>(v),
              "byte_id<2> mismatch");
        CHECK(ptx_byte_id_select<3>(p3) == static_cast<uint8_t>((p3 >> 24u) & 255u) &&
                  ptx_byte_id_select<3>(p3) == static_cast<uint8_t>(v),
              "byte_id<3> mismatch");
    }

    // 2. Odd-panel 16-bit packed scales (J in {0, 1}) with arbitrary upper-16-bit patterns
    for (uint32_t lo = 0u; lo < 256u; ++lo) {
        const uint32_t hi = (lo * 53u + 17u) & 0xFFu;
        const uint32_t s2_zero_hi = lo | (hi << 8u);
        const uint32_t s2_dirty_hi = s2_zero_hi | (0xA55Au << 16u);
        CHECK(ptx_byte_id_select<0>(s2_zero_hi) == static_cast<uint8_t>(s2_zero_hi & 255u),
              "odd panel byte_id<0> zero-hi mismatch");
        CHECK(ptx_byte_id_select<1>(s2_zero_hi) == static_cast<uint8_t>(s2_zero_hi >> 8u),
              "odd panel byte_id<1> zero-hi mismatch");
        CHECK(ptx_byte_id_select<0>(s2_dirty_hi) == static_cast<uint8_t>(lo),
              "odd panel byte_id<0> ignores upper 16 bits");
        CHECK(ptx_byte_id_select<1>(s2_dirty_hi) == static_cast<uint8_t>(hi),
              "odd panel byte_id<1> ignores upper 16 bits");
    }

    // 3. Source-level structural pin on include/ds41_z2b_mxfp8_cuda.cuh
    std::string here = __FILE__;
    const size_t slash = here.find_last_of("/\\");
    std::string path = (slash == std::string::npos) ? "include/ds41_z2b_mxfp8_cuda.cuh"
                                                    : here.substr(0, slash) + "/../include/ds41_z2b_mxfp8_cuda.cuh";
    std::ifstream ifs(path);
    CHECK(ifs.good(), "open include/ds41_z2b_mxfp8_cuda.cuh");
    std::ostringstream oss;
    oss << ifs.rdbuf();
    const std::string src = oss.str();

    CHECK(src.find("template <uint16_t BID_A = 0, uint16_t BID_B = 0>") != std::string::npos,
          "mma_m16n8k32_e4m3_e4m3 templatized on BID_A/BID_B");
    CHECK(src.find("static_assert(BID_A < 4 && BID_B < 4") != std::string::npos,
          "mma_m16n8k32_e4m3_e4m3 validates BID_A/BID_B < 4");
    CHECK(src.find("\"r\"(sfa), \"h\"(bid_a), \"h\"(zero)") != std::string::npos,
          "mma_m16n8k32_e4m3_e4m3 binds bid_a to PTX %11");
    CHECK(src.find("\"r\"(sfb), \"h\"(bid_b), \"h\"(zero)") != std::string::npos,
          "mma_m16n8k32_e4m3_e4m3 binds bid_b to PTX %14");

    // Count all byte_id call sites across apply_pair (x2), wide, TIDE, odd panel, and index
    auto count_substr = [&](const std::string& pat) {
        size_t cnt = 0, pos = 0;
        while ((pos = src.find(pat, pos)) != std::string::npos) {
            ++cnt;
            pos += pat.size();
        }
        return cnt;
    };
    CHECK(count_substr("ptx::mma_m16n8k32_e4m3_e4m3<0, 0>(") == 6u, "6 <0,0> Z2B MMA sites");
    CHECK(count_substr("ptx::mma_m16n8k32_e4m3_e4m3<1, 1>(") == 6u, "6 <1,1> Z2B MMA sites");
    CHECK(count_substr("ptx::mma_m16n8k32_e4m3_e4m3<2, 2>(") == 5u, "5 <2,2> Z2B MMA sites");
    CHECK(count_substr("ptx::mma_m16n8k32_e4m3_e4m3<3, 3>(") == 5u, "5 <3,3> Z2B MMA sites");
    CHECK(count_substr("ptx::mma_m16n8k32_e4m3_e4m3(") == 0u, "zero legacy untemplatized Z2B MMA calls");
    CHECK(src.find("(sfa4 >>") == std::string::npos && src.find("(sfb4 >>") == std::string::npos,
          "zero residual sfa4/sfb4 shift-mask expressions");
    CHECK(src.find("sfa2 & 255u") == std::string::npos && src.find("sfa2 >> 8u") == std::string::npos,
          "zero residual sfa2 shift-mask expressions");
}

}  // namespace

int main() {
    std::printf("=== ds41 Z2B-MXFP8 Host Unit Tests ===\n");
    test_realistic_shapes();
    test_adaptive_skip_and_edge_distributions();
    test_per_row_scales_and_delta4();
    test_multithread_determinism();
    test_fail_closed_corruption();
    test_runtime_bridge_policy();
    test_mma_byte_id_selectors();
    if (g_failures == 0) {
        std::printf("PASS: all Z2B-MXFP8 host tests passed with 0 failures!\n");
        return 0;
    }
    std::fprintf(stderr, "FAIL: %d checks failed\n", g_failures);
    return 1;
}
