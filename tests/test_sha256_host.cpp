// The shared SHA-256: published digests, every length and split around the 64-byte blocks, and the SHA-2 instructions
// against the portable code.
#include "ds41_glp.hpp"
#include "ds41_sha256.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace sha = ds41::sha256;

static void check(bool ok, const char* what, size_t at = 0) {
    if (ok) return;
    std::fprintf(stderr, "FAIL: %s (%zu)\n", what, at);
    std::exit(1);
}

static std::string hex(const sha::Digest& d) {
    char out[65];
    for (size_t i = 0; i < d.size(); ++i) std::snprintf(out + 2 * i, 3, "%02x", d[i]);
    return out;
}

// Pads by the book and uses the portable code only.
static sha::Digest plain(const uint8_t* p, size_t n) {
    std::vector<uint8_t> m(p, p + n);
    m.push_back(0x80u);
    while (m.size() % 64 != 56) m.push_back(0u);
    for (int i = 7; i >= 0; --i) m.push_back(static_cast<uint8_t>((uint64_t{n} * 8) >> (8 * i)));
    uint32_t s[8] = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au, 0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};
    sha::blocks_portable(s, m.data(), m.size() / 64);
    sha::Digest d{};
    for (size_t i = 0; i < 32; ++i) d[i] = static_cast<uint8_t>(s[i / 4] >> (24 - 8 * (i % 4)));
    return d;
}

int main() {
    check(hex(sha::of(nullptr, 0)) == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855", "no bytes");
    check(hex(sha::of("abc", 3)) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad", "abc");
    check(hex(sha::of("abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq", 56)) ==
              "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1", "two blocks");
    const std::string a(1000000, 'a');
    check(hex(sha::of(a.data(), a.size())) == "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0", "a million");

    std::vector<uint8_t> v(70000);
    uint32_t x = 0x9e3779b9u;
    for (auto& b : v) { x ^= x << 13; x ^= x >> 17; x ^= x << 5; b = static_cast<uint8_t>(x >> 11); }
#if defined(DS41_SHA256_ARM)
    for (size_t n = 0; sha::accelerated() && n <= 40; ++n) { // the instructions themselves, from the same state
        uint32_t one[8], two[8];
        std::memcpy(one, v.data() + 31 * n, sizeof(one));
        std::memcpy(two, one, sizeof(two));
        sha::blocks_portable(one, v.data() + 7 * n + 1, n);
        sha::blocks_arm(two, v.data() + 7 * n + 1, n);
        check(std::memcmp(one, two, sizeof(one)) == 0, "instructions against portable code", n);
    }
    if (sha::accelerated()) { // the message begins at the state, so the compiler may see one value for two operands
        uint32_t one[24], two[24];
        for (uint32_t i = 0; i < 24u; ++i) one[i] = two[i] = i * 0x9e3779b9u;
        uint8_t message[64];
        std::memcpy(message, one, sizeof(message));
        sha::blocks_portable(one, message, 1u);
        sha::blocks_arm(two, reinterpret_cast<const uint8_t*>(two), 1u);
        check(std::memcmp(one, two, sizeof(one)) == 0, "message at the state", 0);
    }
#endif
    for (size_t n = 0; n <= 520; ++n) {
        const uint8_t* p = v.data() + n % 17; // any alignment
        const auto want = plain(p, n);
        check(sha::of(p, n) == want, "length", n);
        for (size_t cut = 0; cut <= n; ++cut) {
            sha::Hasher h;
            h.update(p, cut);
            h.update(p + cut, n - cut);
            check(h.finish() == want, "one cut", n * 1000 + cut);
        }
    }
    for (size_t step : {1u, 7u, 63u, 64u, 65u, 1000u, 4096u}) {
        sha::Hasher h;
        for (size_t i = 0; i < v.size(); i += step) h.update(v.data() + i, std::min(step, v.size() - i));
        check(h.finish() == plain(v.data(), v.size()), "many parts", step);
    }
    sha::Hasher le, raw;
    le.update_le32(0x04030201u);
    le.update_le64(0x0c0b0a0908070605ull);
    const uint8_t bytes[12] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
    raw.update(bytes, sizeof(bytes));
    check(le.finish() == raw.finish(), "numbers, low byte first");

    // Padding boundaries (55/56/63/64/65 B and multi-block multiples) + empty-span updates vs ds41::glp::sha256_bytes.
    for (size_t n : {size_t(0), size_t(1), size_t(55), size_t(56), size_t(57), size_t(63), size_t(64), size_t(65),
                     size_t(119), size_t(120), size_t(127), size_t(128), size_t(129)}) {
        const uint8_t* p = v.data() + (n % 13);
        const auto ref = ds41::glp::sha256_bytes(p, n);
        check(sha::of(p, n) == ref, "boundary vs glp::sha256_bytes", n);
        sha::Hasher h;
        h.update(nullptr, 0);
        h.update(p, 0);
        h.update(p, n / 2);
        h.update(nullptr, 0);
        h.update(p + n / 2, n - n / 2);
        h.update(p, 0);
        check(h.finish() == ref, "boundary streaming with empty spans", n);
    }

    // 4-span cert-int8 streaming parity (h_w, h_sc, h_wn, h_bd) vs legacy concatenated sha_buf + glp::sha256_bytes,
    // covering block boundaries and realistic shard proportions + 1-byte corruption detection on every span.
    auto check_cert_4span = [&](size_t vocab_local, size_t hidden_size, bool check_corruption) {
        const size_t w_bytes = vocab_local * hidden_size;
        const size_t v_bytes = vocab_local * sizeof(float);
        std::vector<uint8_t> h_w(w_bytes);
        std::vector<float> h_sc(vocab_local), h_wn(vocab_local), h_bd(vocab_local);
        uint32_t s = static_cast<uint32_t>(vocab_local * 2654435761u ^ hidden_size * 40503u ^ 0x12345678u);
        auto next_u32 = [&]() noexcept -> uint32_t {
            s ^= s << 13; s ^= s >> 17; s ^= s << 5;
            return s;
        };
        for (size_t i = 0; i < w_bytes; ++i) h_w[i] = static_cast<uint8_t>(next_u32() >> 24);
        for (size_t i = 0; i < vocab_local; ++i) {
            h_sc[i] = static_cast<float>(static_cast<int32_t>(next_u32() & 0xFFFFu) - 32768) * 1e-4f;
            h_wn[i] = static_cast<float>(next_u32() & 0xFFFFu) * 1e-3f;
            h_bd[i] = static_cast<float>(next_u32() & 0xFFFFu) * 1e-5f;
        }

        std::vector<uint8_t> concat;
        concat.reserve(w_bytes + 3u * v_bytes);
        concat.insert(concat.end(), h_w.begin(), h_w.end());
        const auto* p_sc = reinterpret_cast<const uint8_t*>(h_sc.data());
        const auto* p_wn = reinterpret_cast<const uint8_t*>(h_wn.data());
        const auto* p_bd = reinterpret_cast<const uint8_t*>(h_bd.data());
        concat.insert(concat.end(), p_sc, p_sc + v_bytes);
        concat.insert(concat.end(), p_wn, p_wn + v_bytes);
        concat.insert(concat.end(), p_bd, p_bd + v_bytes);
        const auto ref = ds41::glp::sha256_bytes(concat.data(), concat.size());

        auto stream_hash = [&]() -> sha::Digest {
            sha::Hasher h;
            h.update(h_w.data(), w_bytes);
            h.update(h_sc.data(), v_bytes);
            h.update(h_wn.data(), v_bytes);
            h.update(h_bd.data(), v_bytes);
            return h.finish();
        };
        const auto got = stream_hash();
        check(got == ref, "cert 4-span streaming parity", vocab_local * 10000 + hidden_size);
        check(got == sha::of(concat.data(), concat.size()), "cert 4-span vs sha::of", vocab_local);

        if (check_corruption) {
            auto flip_and_check = [&](uint8_t* ptr, size_t len, const char* label) {
                for (size_t off : {size_t(0), len / 2, len - 1}) {
                    ptr[off] ^= 0x01u;
                    check(stream_hash() != ref, label, off);
                    ptr[off] ^= 0x01u;
                    check(stream_hash() == ref, "restore after flip", off);
                }
            };
            flip_and_check(h_w.data(), w_bytes, "1-byte corruption in h_w");
            flip_and_check(reinterpret_cast<uint8_t*>(h_sc.data()), v_bytes, "1-byte corruption in h_sc");
            flip_and_check(reinterpret_cast<uint8_t*>(h_wn.data()), v_bytes, "1-byte corruption in h_wn");
            flip_and_check(reinterpret_cast<uint8_t*>(h_bd.data()), v_bytes, "1-byte corruption in h_bd");
        }
    };

    // Block-boundary combinations (w_bytes and v_bytes crossing 55/56/63/64/65 B boundaries).
    for (size_t vl : {size_t(1), size_t(13), size_t(14), size_t(15), size_t(16), size_t(17)}) {
        for (size_t hd : {size_t(4), size_t(55), size_t(56), size_t(63), size_t(64), size_t(65)}) {
            check_cert_4span(vl, hd, vl == 15 && hd == 63);
        }
    }
    // Realistic cert-int8 shard proportions (hidden_size = 5120, multi-MiB weights + 3 float arrays).
    check_cert_4span(1024, 5120, true);
    check_cert_4span(4096, 5120, false);

    std::printf("test_sha256_host: OK, SHA-2 instructions %s\n", sha::accelerated() ? "compared" : "not on this CPU");
    return 0;
}
