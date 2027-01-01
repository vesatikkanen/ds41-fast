#include "ds41_decode_attn_swa.hpp"
#include "ds41_decode_moe_lpt.cuh"
#include "ds41_router_l2_prefetch.hpp"
#include <cassert>
#include <cstdio>
#include <cstring>
#include <vector>

using namespace ds41;

static void attention() {
    using namespace p17g;
    for (int ratio : {1, 2}) {
        for (int m = 5; m <= 7; ++m) {
            for (int pos : {0, 31, 64, 128, 255, 511}) {
                int h = select_decode_attn_heads_per_cta(m, 16, 3, ratio, pos);
                assert(h == 4 && m * 3 * (16 / h) <= 96);
                assert(select_decode_attn_heads_per_cta(m, 16, 3, ratio, pos,
                                                       HeadSplitMode::Force8) == 8);
                assert(select_decode_attn_heads_per_cta(m, 16, 3, ratio, pos,
                                                       HeadSplitMode::Force16) == 16);
            }
            for (int pos : {-1, 512, 2048, 16384, 65536})
                assert(select_decode_attn_heads_per_cta(m, 16, 3, ratio, pos) == 8);
        }
    }
    assert(select_decode_attn_heads_per_cta(8, 16, 3, 1, 64) == 8);
    assert(select_decode_attn_heads_per_cta(6, 32, 3, 1, 64) == 8);
    assert(select_decode_attn_heads_per_cta(6, 16, 4, 1, 64) == 8);
    assert(select_decode_attn_heads_per_cta(6, 16, 1, 0, 64) == 4);
    assert(select_decode_attn_heads_per_cta(6, 16, INT32_MAX, 1, 64) == 16);
}

static void router() {
    using namespace p20bd;
    for (int m = 0; m <= 20; ++m)
        assert(router_ldg256_shape(m, 576, 5120, 0x120) == (m >= 1 && m <= 16));
    for (int i = 1; i < 32; ++i) assert(!router_ldg256_shape(6, 576, 5120, 0x120 + i));
    assert(!router_ldg256_shape(6, 512, 5120, 0));
    assert(!router_ldg256_shape(6, 576, 4096, 0));
    int writers[kMoeInterPerRank / 32]{};
    for (int block = kRouterBlocks; block < kFusedBlocks; ++block)
        ++writers[((block - kRouterBlocks) % kSharedBlocks) / 4];
    for (int n : writers) assert(n == 8);
}

static void scales() {
    using namespace decode_moe_lpt;
    unsetenv("DS41_INLINE_W2_SCALES");
    assert(inline_w2_enabled());
    for (auto v : {"", "0", "y", "10", "1", "1 "}) {
        setenv("DS41_INLINE_W2_SCALES", v, 1);
        assert(inline_w2_enabled() == (v[0] == '\0' || std::strcmp(v, "1") == 0));
    }
    uint8_t bytes[64]{};
    uint32_t word{};
    assert(!w2_descriptor(nullptr, 0, word));
    assert(!w2_descriptor(bytes, inline_w2::kFallback, word));
    for (int mode : {0, 2}) {
        bytes[7] = mode;
        assert(w2_descriptor(bytes, 7, word));
        assert(word == (inline_w2::kFallback | 7u));
    }
    bytes[7] = 1;
    bytes[8] = 255;
    bytes[9] = 1;
    assert(w2_descriptor(bytes, 7, word) && !inline_w2::is_inline(word));
    // Exercise every possible bit pattern, including unaligned source
    // offsets, ignored padding, byte carries, and the final two neutral lanes.
    for (unsigned base : {0u, 126u, 254u, 255u}) {
        bytes[8] = base;
        for (uint32_t mask = 0; mask <= (base == 255 ? 0u : inline_w2::kMask); ++mask) {
            bytes[9] = mask;
            bytes[10] = mask >> 8;
            bytes[11] = (mask >> 16) | 0xfc;
            assert(w2_descriptor(bytes, 7, word));
            assert(word == ((base << 18) | mask));
            uint32_t w[5];
            unpack_w2_descriptor(word, w[0], w[1], w[2], w[3], w[4]);
            for (int i = 0; i < 20; ++i) {
                unsigned expected = i >= 18 ? 127u : base + ((mask >> i) & 1u);
                assert(((w[i / 4] >> (8 * (i % 4))) & 255u) == expected);
            }
        }
    }

    // Width policy & 16-byte W2Rows ABI invariant.
    static_assert(sizeof(W2Rows) == 16u);
    assert(!inline_w2_supported_width(0) && !inline_w2_supported_width(512) &&
           inline_w2_supported_width(576) && inline_w2_supported_width(768) &&
           inline_w2_supported_width(1152) && !inline_w2_supported_width(2304));
    assert(!inline_w2_uses_u64(576) && !inline_w2_uses_u64(768) && inline_w2_uses_u64(1152));
    assert(inline_w2_table_bytes(576) == inline_w2_table_bytes(768));
    assert(inline_w2_table_bytes(1152) > inline_w2_table_bytes(576));
    assert(inline_w2_table_bytes(2304) == 0ULL);
    {
        const uint32_t* p32 = nullptr;
        const W2Rows r0{};
        assert(r0.table == nullptr && !r0.descriptors);
        const W2Rows r2(&p32, true);
        assert(r2.table == &p32 && r2.descriptors);
    }
}

static void scales_tp3_24() {
    using namespace decode_moe_lpt;
    namespace tp3 = ds41::inline_w2_tp3;

    // 1. Fail-closed bounds, nullptr, and fallback sentinels.
    uint8_t bytes[128]{};
    uint32_t word = 0u;
    assert(!w2_descriptor_24(nullptr, 0u, word));
    assert(!w2_descriptor_24(bytes, tp3::kFallback, word));
    assert(!tp3::encode(nullptr, 0u, word));
    assert(!tp3::decode(0u, nullptr));
    assert(!tp3::encode_from_hybrid(nullptr, 0u, 32u, word));
    assert(!tp3::encode_from_hybrid(bytes, 32u, 32u, word));

    // Mode 0 (raw 24 B) and Mode 2 (2-bit 6 B) always emit fallback offset and decode bit-identically.
    {
        uint8_t ref[24]{}, dec[24]{};
        // Mode 0 at unaligned offset 7.
        bytes[7] = 0u;
        for (unsigned i = 0u; i < 24u; ++i) {
            ref[i] = static_cast<uint8_t>((i * 11u) & 0xFFu);
            bytes[8u + i] = ref[i];
        }
        assert(w2_descriptor_24(bytes, 7u, word));
        assert(!tp3::is_inline(word) && word == (tp3::kFallback | 7u));
        uint32_t hyb_word = 0u;
        assert(tp3::encode_from_hybrid(bytes, 7u, sizeof(bytes), hyb_word) && hyb_word == word);
        assert(tp3::decode(word, dec, bytes, sizeof(bytes)));
        assert(std::memcmp(ref, dec, 24u) == 0);
        // Truncated mode-0 rejected.
        assert(!tp3::encode_from_hybrid(bytes, 7u, 7u + 24u, hyb_word));
        assert(!tp3::decode(word, dec, bytes, 7u + 24u));

        // Mode 2 at unaligned offset 13 (span = 3).
        std::memset(bytes, 0, sizeof(bytes));
        bytes[13] = 2u;
        bytes[14] = 120u;
        for (unsigned i = 0u; i < 24u; ++i) {
            const unsigned d = i & 3u;
            ref[i] = static_cast<uint8_t>(120u + d);
            bytes[15u + (i * 2u) / 8u] |= static_cast<uint8_t>(d << ((i * 2u) % 8u));
        }
        assert(w2_descriptor_24(bytes, 13u, word));
        assert(!tp3::is_inline(word) && word == (tp3::kFallback | 13u));
        assert(tp3::encode_from_hybrid(bytes, 13u, sizeof(bytes), hyb_word) && hyb_word == word);
        assert(tp3::decode(word, dec, bytes, sizeof(bytes)));
        assert(std::memcmp(ref, dec, 24u) == 0);
        // Corrupt mode-2 overflow (base 254 + delta 2 > 255) rejected.
        bytes[14] = 254u;
        assert(!tp3::encode_from_hybrid(bytes, 13u, sizeof(bytes), hyb_word));
        assert(!tp3::decode(word, dec, bytes, sizeof(bytes)));
        // Corrupt mode > 2 rejected.
        bytes[13] = 3u;
        assert(!tp3::encode_from_hybrid(bytes, 13u, sizeof(bytes), hyb_word));
        assert(!tp3::decode(word, dec, bytes, sizeof(bytes)));
    }

    // 2. Sweep ALL 256 base exponents [0..255]: [96..223] pack inline; <96 or >223 fall back cleanly.
    for (unsigned base = 0u; base <= 255u; ++base) {
        const uint32_t mask = (base == 255u) ? 0u : 0x00A55A3Cu;
        std::memset(bytes, 0, sizeof(bytes));
        bytes[5] = 1u;
        bytes[6] = static_cast<uint8_t>(base);
        bytes[7] = static_cast<uint8_t>(mask & 0xFFu);
        bytes[8] = static_cast<uint8_t>((mask >> 8) & 0xFFu);
        bytes[9] = static_cast<uint8_t>((mask >> 16) & 0xFFu);

        uint8_t ref[24]{}, dec[24]{};
        for (unsigned i = 0u; i < 24u; ++i) ref[i] = static_cast<uint8_t>(base + ((mask >> i) & 1u));

        const bool expect_inline = (base >= tp3::kBaseMin && base <= tp3::kBaseMax);
        uint32_t w_desc = 0u, w_enc = 0u, w_hyb = 0u;
        assert(w2_descriptor_24(bytes, 5u, w_desc));
        assert(tp3::encode(ref, 5u, w_enc));
        assert(tp3::encode_from_hybrid(bytes, 5u, sizeof(bytes), w_hyb));
        assert(w_desc == w_enc && w_desc == w_hyb);
        assert(tp3::is_inline(w_desc) == expect_inline);
        if (expect_inline) {
            assert(w_desc == (((base - tp3::kBaseBias) << tp3::kBaseShift) | mask));
            uint32_t w[6]{};
            unpack_w2_descriptor_24(w_desc, w);
            for (unsigned i = 0u; i < 24u; ++i) {
                const unsigned got = (w[i / 4u] >> (8u * (i % 4u))) & 0xFFu;
                assert(got == ref[i]);
            }
            assert(tp3::decode(w_desc, dec));
            assert(std::memcmp(ref, dec, 24u) == 0);
        } else {
            assert(w_desc == (tp3::kFallback | 5u));
            assert(tp3::decode(w_desc, dec, bytes, sizeof(bytes)));
            assert(std::memcmp(ref, dec, 24u) == 0);
        }
    }

    // Corrupt mode-1 base==255 with non-zero delta rejected by encode_from_hybrid & decode, and falls back in w2_descriptor_24.
    bytes[5] = 1u;
    bytes[6] = 255u;
    bytes[7] = 1u;
    bytes[8] = 0u;
    bytes[9] = 0u;
    assert(w2_descriptor_24(bytes, 5u, word) && word == (tp3::kFallback | 5u));
    assert(!tp3::encode_from_hybrid(bytes, 5u, sizeof(bytes), word));
    uint8_t dec24[24]{};
    assert(!tp3::decode(tp3::kFallback | 5u, dec24, bytes, sizeof(bytes)));

    // 3. Exhaustive single-bit delta lanes 0..23 + edge masks + 10,000 pseudo-random 24-bit masks.
    std::vector<uint32_t> masks = {0u, tp3::kMask, 0x555555u, 0xAAAAAAu, 0x0F0F0Fu, 0xF0F0F0u};
    for (unsigned b = 0u; b < 24u; ++b) masks.push_back(1u << b);
    uint64_t rng = 0x9E3779B97F4A7C15ULL;
    for (int i = 0; i < 10000; ++i) {
        rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
        masks.push_back(static_cast<uint32_t>(rng) & tp3::kMask);
    }
    for (unsigned base : {96u, 127u, 128u, 223u}) {
        bytes[3] = 1u;
        bytes[4] = static_cast<uint8_t>(base);
        for (uint32_t m : masks) {
            bytes[5] = static_cast<uint8_t>(m & 0xFFu);
            bytes[6] = static_cast<uint8_t>((m >> 8) & 0xFFu);
            bytes[7] = static_cast<uint8_t>((m >> 16) & 0xFFu);
            assert(w2_descriptor_24(bytes, 3u, word));
            assert(tp3::is_inline(word) && word == (((base - tp3::kBaseBias) << tp3::kBaseShift) | m));
            uint32_t w[6]{};
            unpack_w2_descriptor_24(word, w);
            for (unsigned i = 0u; i < 24u; ++i) {
                const unsigned got = (w[i / 4u] >> (8u * (i % 4u))) & 0xFFu;
                const unsigned expected = base + ((m >> i) & 1u);
                assert(got == expected);
            }
        }
    }

    // 4. Directly exercise decode_row_scales_24_fast across inline, fallback (mode 0, mode 1
    //    out-of-range base, mode 2), plain offsets (descriptors=false), raw (o2_e=nullptr at
    //    all 4 byte alignments), and rows past N.
    {
        std::vector<uint8_t> blob(1024u, 0u);
        uint32_t offs[5]{};
        uint32_t descs[5]{};
        uint8_t expected[5][24]{};
        size_t pos = 3u;

        // Row 0: mode 0 (raw 24 B)
        offs[0] = static_cast<uint32_t>(pos);
        blob[pos++] = 0u;
        for (unsigned i = 0u; i < 24u; ++i) {
            expected[0][i] = static_cast<uint8_t>(40u + i * 7u);
            blob[pos++] = expected[0][i];
        }
        // Row 1: mode 1, in-range base 125 (inline)
        offs[1] = static_cast<uint32_t>(pos);
        blob[pos++] = 1u;
        blob[pos++] = 125u;
        const uint32_t m1 = 0x00C3A519u;
        blob[pos++] = static_cast<uint8_t>(m1 & 0xFFu);
        blob[pos++] = static_cast<uint8_t>((m1 >> 8) & 0xFFu);
        blob[pos++] = static_cast<uint8_t>((m1 >> 16) & 0xFFu);
        for (unsigned i = 0u; i < 24u; ++i) expected[1][i] = static_cast<uint8_t>(125u + ((m1 >> i) & 1u));
        // Row 2: mode 1, out-of-range base 80 (< 96 -> fallback)
        offs[2] = static_cast<uint32_t>(pos);
        blob[pos++] = 1u;
        blob[pos++] = 80u;
        const uint32_t m2 = 0x005AA5F0u;
        blob[pos++] = static_cast<uint8_t>(m2 & 0xFFu);
        blob[pos++] = static_cast<uint8_t>((m2 >> 8) & 0xFFu);
        blob[pos++] = static_cast<uint8_t>((m2 >> 16) & 0xFFu);
        for (unsigned i = 0u; i < 24u; ++i) expected[2][i] = static_cast<uint8_t>(80u + ((m2 >> i) & 1u));
        // Row 3: mode 1, out-of-range base 230 (> 223 -> fallback)
        offs[3] = static_cast<uint32_t>(pos);
        blob[pos++] = 1u;
        blob[pos++] = 230u;
        const uint32_t m3 = 0x00F00F55u;
        blob[pos++] = static_cast<uint8_t>(m3 & 0xFFu);
        blob[pos++] = static_cast<uint8_t>((m3 >> 8) & 0xFFu);
        blob[pos++] = static_cast<uint8_t>((m3 >> 16) & 0xFFu);
        for (unsigned i = 0u; i < 24u; ++i) expected[3][i] = static_cast<uint8_t>(230u + ((m3 >> i) & 1u));
        // Row 4: mode 2 (2-bit deltas, 6 bytes -> fallback)
        offs[4] = static_cast<uint32_t>(pos);
        blob[pos++] = 2u;
        blob[pos++] = 110u;
        for (unsigned i = 0u; i < 24u; ++i) {
            const unsigned d = (i * 5u + 1u) & 3u;
            expected[4][i] = static_cast<uint8_t>(110u + d);
            blob[pos + (i * 2u) / 8u] |= static_cast<uint8_t>(d << ((i * 2u) % 8u));
        }

        for (int r = 0; r < 5; ++r) {
            assert(w2_descriptor_24(blob.data(), offs[r], descs[r]));
        }
        assert(!tp3::is_inline(descs[0]) && tp3::is_inline(descs[1]) && !tp3::is_inline(descs[2]) &&
               !tp3::is_inline(descs[3]) && !tp3::is_inline(descs[4]));

        for (int r = 0; r < 5; ++r) {
            uint32_t w_plain[6]{}, w_desc[6]{};
            decode_row_scales_24_fast(blob.data(), offs, false, r, 5, w_plain);
            decode_row_scales_24_fast(blob.data(), descs, true, r, 5, w_desc);
            for (int k = 0; k < 6; ++k) assert(w_plain[k] == w_desc[k]);
            for (unsigned i = 0u; i < 24u; ++i) {
                assert(((w_desc[i / 4u] >> (8u * (i % 4u))) & 0xFFu) == expected[r][i]);
            }
        }
        // Row past N -> neutral 0x7F7F7F7Fu.
        uint32_t w_oob[6]{};
        decode_row_scales_24_fast(blob.data(), descs, true, 5, 5, w_oob);
        for (int k = 0; k < 6; ++k) assert(w_oob[k] == 0x7F7F7F7Fu);

        // Raw scales (o2_e == nullptr) at all 4 byte alignments (0..3).
        std::vector<uint8_t> raw_buf(4u + 2u * 24u, 0u);
        for (size_t align = 0u; align < 4u; ++align) {
            uint8_t* raw = raw_buf.data() + align;
            for (unsigned i = 0u; i < 48u; ++i) raw[i] = static_cast<uint8_t>(60u + i * 3u);
            for (int r = 0; r < 2; ++r) {
                uint32_t w_raw[6]{};
                decode_row_scales_24_fast(raw, nullptr, false, r, 2, w_raw);
                for (unsigned i = 0u; i < 24u; ++i) {
                    assert(((w_raw[i / 4u] >> (8u * (i % 4u))) & 0xFFu) == raw[r * 24 + i]);
                }
            }
        }
    }
}

static void scales_tp2_36() {
    using namespace decode_moe_lpt;
    namespace u64 = ds41::inline_w2_u64;

    uint8_t bytes[128]{};
    uint64_t word = 0ULL;
    assert(!w2_descriptor_36(nullptr, 0u, word));

    // Mode 0 (raw 36 B) and Mode 2 (2-bit 9 B) emit kFallback64 | offset and decode bit-identically.
    {
        uint8_t ref[36]{}, dec[36]{};
        bytes[9] = 0u;
        for (unsigned i = 0u; i < 36u; ++i) {
            ref[i] = static_cast<uint8_t>((i * 7u + 3u) & 0xFFu);
            bytes[10u + i] = ref[i];
        }
        assert(w2_descriptor_36(bytes, 9u, word));
        assert(!u64::is_inline(word) && word == (u64::kFallback | 9ULL));
        assert(u64::decode(word, dec, bytes, sizeof(bytes)));
        assert(std::memcmp(ref, dec, 36u) == 0);

        std::memset(bytes, 0, sizeof(bytes));
        bytes[11] = 2u;
        bytes[12] = 115u;
        for (unsigned i = 0u; i < 36u; ++i) {
            const unsigned d = (i * 3u) & 3u;
            ref[i] = static_cast<uint8_t>(115u + d);
            bytes[13u + (i * 2u) / 8u] |= static_cast<uint8_t>(d << ((i * 2u) % 8u));
        }
        assert(w2_descriptor_36(bytes, 11u, word));
        assert(!u64::is_inline(word) && word == (u64::kFallback | 11ULL));
        assert(u64::decode(word, dec, bytes, sizeof(bytes)));
        assert(std::memcmp(ref, dec, 36u) == 0);
    }

    // Corrupt mode-1 base==255 with non-zero delta falls back in w2_descriptor_36.
    bytes[7] = 1u;
    bytes[8] = 255u;
    bytes[9] = 1u;
    assert(w2_descriptor_36(bytes, 7u, word) && word == (u64::kFallback | 7ULL));

    // Sweep ALL 256 base exponents [0..255] + single-bit lanes 0..35 + dirty upper nibble in byte 6 + random masks.
    std::vector<uint64_t> masks = {0ULL, u64::kMask, 0x555555555ULL, 0xAAAAAAAAAULL,
                                   0x00003FFFFULL, 0xFFFFC0000ULL};
    for (unsigned b = 0u; b < 36u; ++b) masks.push_back(uint64_t{1} << b);
    uint64_t rng = 0xD1B54A32D192ED03ULL;
    for (int i = 0; i < 5000; ++i) {
        rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
        masks.push_back(rng & u64::kMask);
    }

    for (unsigned base = 0u; base <= 255u; ++base) {
        const uint64_t m = (base == 255u) ? 0ULL : (0x9A5C3E17FULL & u64::kMask);
        bytes[3] = 1u;
        bytes[4] = static_cast<uint8_t>(base);
        bytes[5] = static_cast<uint8_t>(m & 0xFFu);
        bytes[6] = static_cast<uint8_t>((m >> 8) & 0xFFu);
        bytes[7] = static_cast<uint8_t>((m >> 16) & 0xFFu);
        bytes[8] = static_cast<uint8_t>((m >> 24) & 0xFFu);
        bytes[9] = static_cast<uint8_t>(((m >> 32) & 0x0Fu) | 0xF0u); // dirty upper nibble must be masked off
        assert(w2_descriptor_36(bytes, 3u, word));
        assert(u64::is_inline(word) && word == ((uint64_t(base) << u64::kScales) | m));
        for (int kc = 0; kc < 2; ++kc) {
            uint32_t w[5]{};
            unpack_w2_descriptor_36_chunk(word, kc, w[0], w[1], w[2], w[3], w[4]);
            for (int i = 0; i < 20; ++i) {
                const unsigned got = (w[i / 4] >> (8 * (i % 4))) & 0xFFu;
                const unsigned expected = (i >= 18) ? 127u : base + static_cast<unsigned>((m >> (kc * 18 + i)) & 1ULL);
                assert(got == expected);
            }
        }
    }

    for (unsigned base : {0u, 95u, 96u, 127u, 223u, 254u}) {
        bytes[5] = 1u;
        bytes[6] = static_cast<uint8_t>(base);
        for (uint64_t m : masks) {
            bytes[7]  = static_cast<uint8_t>(m & 0xFFu);
            bytes[8]  = static_cast<uint8_t>((m >> 8) & 0xFFu);
            bytes[9]  = static_cast<uint8_t>((m >> 16) & 0xFFu);
            bytes[10] = static_cast<uint8_t>((m >> 24) & 0xFFu);
            bytes[11] = static_cast<uint8_t>(((m >> 32) & 0x0Fu) | 0xF0u);
            assert(w2_descriptor_36(bytes, 5u, word));
            assert(u64::is_inline(word) && word == ((uint64_t(base) << u64::kScales) | m));
            for (int kc = 0; kc < 2; ++kc) {
                uint32_t w[5]{};
                unpack_w2_descriptor_36_chunk(word, kc, w[0], w[1], w[2], w[3], w[4]);
                for (int i = 0; i < 20; ++i) {
                    const unsigned got = (w[i / 4] >> (8 * (i % 4))) & 0xFFu;
                    const unsigned expected = (i >= 18) ? 127u : base + static_cast<unsigned>((m >> (kc * 18 + i)) & 1ULL);
                    assert(got == expected);
                }
            }
        }
    }

    // Directly exercise decode_row_scales_36_chunk_from_desc across inline, fallback (mode 0,
    // mode 1 fallback, mode 2), both chunks kc=0..1, neutral upper lanes, and gn >= N.
    {
        std::vector<uint8_t> blob(1024u, 0u);
        uint32_t offs[4]{};
        uint64_t descs[4]{};
        uint8_t expected[4][36]{};
        size_t pos = 5u;

        // Row 0: mode 0 (raw 36 B -> fallback)
        offs[0] = static_cast<uint32_t>(pos);
        blob[pos++] = 0u;
        for (unsigned i = 0u; i < 36u; ++i) {
            expected[0][i] = static_cast<uint8_t>(25u + i * 5u);
            blob[pos++] = expected[0][i];
        }
        // Row 1: mode 1 (inline)
        offs[1] = static_cast<uint32_t>(pos);
        blob[pos++] = 1u;
        blob[pos++] = 130u;
        const uint64_t m1 = 0xD5A39C617ULL & u64::kMask;
        for (unsigned b = 0u; b < 5u; ++b) blob[pos++] = static_cast<uint8_t>((m1 >> (b * 8u)) & 0xFFu);
        for (unsigned i = 0u; i < 36u; ++i) expected[1][i] = static_cast<uint8_t>(130u + ((m1 >> i) & 1ULL));
        // Row 2: mode 1 forced through fallback sentinel to exercise mode-1 fallback chunking (kc=0,1).
        offs[2] = static_cast<uint32_t>(pos);
        blob[pos++] = 1u;
        blob[pos++] = 92u;
        const uint64_t m2 = 0xA93C55E21ULL & u64::kMask;
        for (unsigned b = 0u; b < 5u; ++b) blob[pos++] = static_cast<uint8_t>((m2 >> (b * 8u)) & 0xFFu);
        for (unsigned i = 0u; i < 36u; ++i) expected[2][i] = static_cast<uint8_t>(92u + ((m2 >> i) & 1ULL));
        // Row 3: mode 2 (2-bit deltas, 9 bytes -> fallback)
        offs[3] = static_cast<uint32_t>(pos);
        blob[pos++] = 2u;
        blob[pos++] = 118u;
        for (unsigned i = 0u; i < 36u; ++i) {
            const unsigned d = (i * 3u + 2u) & 3u;
            expected[3][i] = static_cast<uint8_t>(118u + d);
            blob[pos + (i * 2u) / 8u] |= static_cast<uint8_t>(d << ((i * 2u) % 8u));
        }

        assert(w2_descriptor_36(blob.data(), offs[0], descs[0]) && !u64::is_inline(descs[0]));
        assert(w2_descriptor_36(blob.data(), offs[1], descs[1]) && u64::is_inline(descs[1]));
        descs[2] = u64::kFallback | static_cast<uint64_t>(offs[2]); // explicit fallback sentinel for mode-1 path
        assert(w2_descriptor_36(blob.data(), offs[3], descs[3]) && !u64::is_inline(descs[3]));

        for (int r = 0; r < 4; ++r) {
            for (int kc = 0; kc < 2; ++kc) {
                uint32_t w[5]{};
                decode_row_scales_36_chunk_from_desc(blob.data(), descs[r], r, 4, kc, w[0], w[1], w[2], w[3], w[4]);
                for (int i = 0; i < 20; ++i) {
                    const unsigned got = (w[i / 4] >> (8 * (i % 4))) & 0xFFu;
                    const unsigned exp = (i >= 18) ? 127u : expected[r][kc * 18 + i];
                    assert(got == exp);
                }
            }
        }
        uint32_t w_oob[5]{};
        decode_row_scales_36_chunk_from_desc(blob.data(), descs[1], 4, 4, 0,
                                             w_oob[0], w_oob[1], w_oob[2], w_oob[3], w_oob[4]);
        for (int k = 0; k < 5; ++k) assert(w_oob[k] == 0x7F7F7F7Fu);
    }
}

int main() {
    attention();
    router();
    scales();
    scales_tp3_24();
    scales_tp2_36();
    std::puts("[PASS] P41F attention dispatch, router shape, inline W2 scale words (TP4/TP3/TP2)");
}
