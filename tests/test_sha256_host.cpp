// The shared SHA-256: published digests, every length and split around the 64-byte blocks, and the SHA-2 instructions
// against the portable code.
#include "ds41_sha256.hpp"

#include <cstdio>
#include <cstdlib>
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
    std::printf("test_sha256_host: OK, SHA-2 instructions %s\n", sha::accelerated() ? "compared" : "not on this CPU");
    return 0;
}
