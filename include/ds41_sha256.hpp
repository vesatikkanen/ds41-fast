#pragma once
// ============================================================================
// ds41_sha256.hpp: SHA-256 (FIPS 180-4) for packs, expert files, the image encoder and the KV files.
//
// Uses the SHA-2 instructions of ARMv8 when the CPU has them (GB10 and Apple silicon do), about ten times faster than the
// portable code. A start hashes 13 to 18 GB on one thread, so this decides how long it takes. On Linux the kernel is asked
// at run time, and a CPU without the instructions takes the portable code. Both give the same digest.
// front/src/sha256.rs is the counterpart of the Rust server.
// ============================================================================

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>

#if defined(__aarch64__) && !defined(__AARCH64EB__) && (defined(__linux__) || defined(__APPLE__))
#define DS41_SHA256_ARM 1
#if defined(__linux__)
#include <sys/auxv.h>
#endif
#endif

namespace ds41::sha256 {

using Digest = std::array<uint8_t, 32>;

inline constexpr uint32_t kRound[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u,
};

// Adds n blocks of 64 bytes to the state. Every CPU can run this one.
inline void blocks_portable(uint32_t state[8], const uint8_t* p, size_t n) noexcept {
    const auto rotr = [](uint32_t x, int k) noexcept { return (x >> k) | (x << (32 - k)); };
    for (; n > 0u; --n, p += 64) {
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (static_cast<uint32_t>(p[4 * i]) << 24) | (static_cast<uint32_t>(p[4 * i + 1]) << 16) |
                   (static_cast<uint32_t>(p[4 * i + 2]) << 8) | static_cast<uint32_t>(p[4 * i + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = state[0], b = state[1], c = state[2], d = state[3];
        uint32_t e = state[4], f = state[5], g = state[6], h = state[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t t1 = h + (rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25)) + ((e & f) ^ (~e & g)) + kRound[i] + w[i];
            const uint32_t t2 = (rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22)) + ((a & b) ^ (a & c) ^ (b & c));
            h = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        state[0] += a; state[1] += b; state[2] += c; state[3] += d;
        state[4] += e; state[5] += f; state[6] += g; state[7] += h;
    }
}

#if defined(DS41_SHA256_ARM)
// The same with the instructions. Assembly and not intrinsics: the front end of CUDA 13.0 cannot read arm_neon.h, and this
// way every object file compiles the same function, whatever its -march. v0, v1: state, v2, v3: state before the block,
// v4-v7: the last 16 words of the message, v16-v31: round constants.
inline void blocks_arm(uint32_t state[8], const uint8_t* p, size_t n) noexcept {
    if (n == 0u) return;
    const uint32_t* k = kRound;
#define DS41_SHA256_ROUNDS4(K, M) \
    "add v8.4s, " M ".4s, " K ".4s\n mov v9.16b, v0.16b\n sha256h q0, q1, v8.4s\n sha256h2 q1, q9, v8.4s\n"
#define DS41_SHA256_NEXT4(M0, M1, M2, M3) "sha256su0 " M0 ".4s, " M1 ".4s\n sha256su1 " M0 ".4s, " M2 ".4s, " M3 ".4s\n"
#define DS41_SHA256_ROUNDS16(K0, K1, K2, K3) \
    DS41_SHA256_ROUNDS4(K0, "v4") DS41_SHA256_ROUNDS4(K1, "v5") DS41_SHA256_ROUNDS4(K2, "v6") DS41_SHA256_ROUNDS4(K3, "v7")
#define DS41_SHA256_NEXT16 \
    DS41_SHA256_NEXT4("v4", "v5", "v6", "v7") DS41_SHA256_NEXT4("v5", "v6", "v7", "v4") \
    DS41_SHA256_NEXT4("v6", "v7", "v4", "v5") DS41_SHA256_NEXT4("v7", "v4", "v5", "v6")
    __asm__ __volatile__(
        ".arch_extension crypto\n"
        "ld1 {v16.4s-v19.4s}, [%[k]], #64\n ld1 {v20.4s-v23.4s}, [%[k]], #64\n"
        "ld1 {v24.4s-v27.4s}, [%[k]], #64\n ld1 {v28.4s-v31.4s}, [%[k]]\n"
        "ld1 {v0.4s-v1.4s}, [%[state]]\n"
        "1:\n"
        "ld1 {v4.16b-v7.16b}, [%[p]], #64\n"
        "rev32 v4.16b, v4.16b\n rev32 v5.16b, v5.16b\n rev32 v6.16b, v6.16b\n rev32 v7.16b, v7.16b\n"
        "mov v2.16b, v0.16b\n mov v3.16b, v1.16b\n"
        DS41_SHA256_ROUNDS16("v16", "v17", "v18", "v19") DS41_SHA256_NEXT16
        DS41_SHA256_ROUNDS16("v20", "v21", "v22", "v23") DS41_SHA256_NEXT16
        DS41_SHA256_ROUNDS16("v24", "v25", "v26", "v27") DS41_SHA256_NEXT16
        DS41_SHA256_ROUNDS16("v28", "v29", "v30", "v31")
        "add v0.4s, v0.4s, v2.4s\n add v1.4s, v1.4s, v3.4s\n"
        "subs %[n], %[n], #1\n b.ne 1b\n"
        "st1 {v0.4s-v1.4s}, [%[state]]\n"
        : [p] "+&r"(p), [n] "+&r"(n), [k] "+&r"(k)
        : [state] "r"(state)
        : "cc", "memory", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v16", "v17", "v18", "v19", "v20", "v21",
          "v22", "v23", "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31");
#undef DS41_SHA256_ROUNDS4
#undef DS41_SHA256_NEXT4
#undef DS41_SHA256_ROUNDS16
#undef DS41_SHA256_NEXT16
}
#endif

// Does this CPU have the SHA-2 instructions?
inline bool accelerated() noexcept {
#if defined(DS41_SHA256_ARM) && defined(__linux__)
    static const bool on = (::getauxval(AT_HWCAP) & HWCAP_SHA2) != 0u;
    return on;
#elif defined(DS41_SHA256_ARM)
    return true;
#else
    return false;
#endif
}

inline void blocks(uint32_t state[8], const uint8_t* p, size_t n) noexcept {
#if defined(DS41_SHA256_ARM)
    if (accelerated()) return blocks_arm(state, p, n);
#endif
    blocks_portable(state, p, n);
}

class Hasher {
public:
    void update(const void* data, size_t len) noexcept {
        if (!data || len == 0u) return;
        const auto* p = static_cast<const uint8_t*>(data);
        bytes_ += len;
        if (held_ > 0u) {
            const size_t take = std::min(sizeof(buf_) - held_, len);
            std::memcpy(buf_ + held_, p, take);
            held_ += take;
            p += take;
            len -= take;
            if (held_ < sizeof(buf_)) return;
            blocks(state_, buf_, 1u);
            held_ = 0u;
        }
        if (len >= 64u) blocks(state_, p, len / 64u);
        held_ = len % 64u;
        if (held_ > 0u) std::memcpy(buf_, p + (len - held_), held_);
    }

    void update_le32(uint32_t v) noexcept { update_le(v, 4); }
    void update_le64(uint64_t v) noexcept { update_le(v, 8); }

    void finish(uint8_t out[32]) noexcept {
        const uint64_t bits = bytes_ * 8u;
        buf_[held_++] = 0x80u;
        if (held_ > 56u) {
            std::memset(buf_ + held_, 0, sizeof(buf_) - held_);
            blocks(state_, buf_, 1u);
            held_ = 0u;
        }
        std::memset(buf_ + held_, 0, 56u - held_);
        for (int i = 0; i < 8; ++i) buf_[56 + i] = static_cast<uint8_t>(bits >> (56 - 8 * i));
        blocks(state_, buf_, 1u);
        for (int i = 0; i < 32; ++i) out[i] = static_cast<uint8_t>(state_[i / 4] >> (24 - 8 * (i % 4)));
    }

    Digest finish() noexcept {
        Digest out{};
        finish(out.data());
        return out;
    }

private:
    void update_le(uint64_t v, int n) noexcept {
        uint8_t b[8];
        for (int i = 0; i < n; ++i) b[i] = static_cast<uint8_t>(v >> (8 * i));
        update(b, static_cast<size_t>(n));
    }

    uint32_t state_[8] = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au, 0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};
    uint64_t bytes_ = 0u;
    uint8_t  buf_[64]{};
    size_t   held_ = 0u; // bytes in buf_, below 64 between two calls
};

inline Digest of(const void* data, size_t len) noexcept {
    Hasher h;
    h.update(data, len);
    return h.finish();
}

} // namespace ds41::sha256
