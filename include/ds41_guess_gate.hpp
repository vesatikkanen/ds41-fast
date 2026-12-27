#pragma once

// ============================================================================
// include/ds41_guess_gate.hpp — A small copy of the router that only guesses
//
// The guess of `ds41_nvme_router_pred.hpp` reads the whole router of the next layer, 3.9 MB, while the experts of this
// layer want the same memory. It only tells the drive what to read, so a coarser copy will do: 4 bits per weight, one
// scale per 32 weights of a row, 1.1 MB per layer. The real router keeps its own weights, so no output bit depends on
// the copy. DS41_OFFLOAD_ROUTER_PRED_GATE4=1 makes one for every layer that is guessed. Opt-in.
//
// The copy may hold any matrix [384, 5120], the learned one of a guess file as well. Every column can take a factor
// along: with ffn_norm of the next layer / ffn_norm of this one the state is scaled as the next router expects it.
//
// Layout of one layer: 48 blocks of 8 experts, one per CTA. `words[block][5120]` holds the weights of a column, expert k
// in bits 4k..4k+3 as value + 8. `scales[block][160][8]` are bf16.
// ============================================================================

#include "ds41_config.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

#ifdef __CUDACC__
#define DS41_GUESS_GATE_HD __host__ __device__
#else
#define DS41_GUESS_GATE_HD
#endif

namespace ds41::guess_gate {

inline constexpr int    kExperts     = 8;  // of one block
inline constexpr int    kBlocks      = kNumRoutedExperts / kExperts;
inline constexpr int    kScaleCols   = 32; // weights that share a scale
inline constexpr int    kScales      = kHiddenSize / kScaleCols;
inline constexpr size_t kWordBytes   = size_t(kBlocks) * kHiddenSize * sizeof(uint32_t);
inline constexpr size_t kLayerBytes  = kWordBytes + size_t(kBlocks) * kScales * kExperts * sizeof(uint16_t);
inline constexpr int    kTries       = 12; // scales tried per group
static_assert(kNumRoutedExperts % kExperts == 0 && kHiddenSize % kScaleCols == 0 && kLayerBytes % 16 == 0);

DS41_GUESS_GATE_HD inline float bf16_up(uint16_t v) noexcept {
    const uint32_t u = uint32_t(v) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
DS41_GUESS_GATE_HD inline uint16_t bf16_near(float f) noexcept {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}
DS41_GUESS_GATE_HD inline int nibble(float w, float scale) noexcept { // -8..7
    const float q = scale > 0.0f ? nearbyintf(w / scale) : 0.0f;
    return static_cast<int>(q < -8.0f ? -8.0f : q > 7.0f ? 7.0f : q);
}
// What a column is multiplied by, so that a state under the norm weights of one layer fits the router of the next.
DS41_GUESS_GATE_HD inline float column_factor(const uint16_t* to_norm, const uint16_t* from_norm, int col) noexcept {
    if (to_norm == nullptr || from_norm == nullptr) return 1.0f;
    const float from = bf16_up(from_norm[col]);
    return from != 0.0f ? bf16_up(to_norm[col]) / from : 0.0f;
}
struct Group { // the 32 weights of one scale
    const uint16_t *row, *to_norm, *from_norm; // of one expert, [5120]
    int             col;                       // the first one
    DS41_GUESS_GATE_HD float operator()(int j) const noexcept { return bf16_up(row[col + j]) * column_factor(to_norm, from_norm, col + j); }
};
// The scale with the smallest square error for these weights, as bf16. The FMAs are written out, so that every compiler
// rounds alike and the host twin finds the same bits.
DS41_GUESS_GATE_HD inline uint16_t best_scale(const Group& weight) noexcept {
    float most = 0.0f;
    for (int j = 0; j < kScaleCols; ++j) most = fmaxf(most, fabsf(weight(j)));
    uint16_t best  = 0u;
    float    least = 3e38f;
    for (int t = 0; t < kTries; ++t) {
        const uint16_t b = bf16_near(most / 7.0f * fmaf(-0.05f, static_cast<float>(t), 1.0f));
        const float    s = bf16_up(b);
        float err = 0.0f;
        for (int j = 0; j < kScaleCols; ++j) {
            const float d = fmaf(-static_cast<float>(nibble(weight(j), s)), s, weight(j));
            err = fmaf(d, d, err);
        }
        if (err < least) {
            least = err;
            best  = b;
        }
    }
    return best;
}

DS41_GUESS_GATE_HD constexpr size_t word_at(int expert, int col) noexcept { return size_t(expert / kExperts) * kHiddenSize + size_t(col); }
DS41_GUESS_GATE_HD constexpr size_t scale_at(int expert, int col) noexcept {
    return (size_t(expert / kExperts) * kScales + size_t(col / kScaleCols)) * kExperts + size_t(expert % kExperts);
}

// Host twins of the kernels in `ds41_guess_gate.cuh`. `matrix` = bf16 [384, 5120].
inline void build_host(const uint16_t* matrix, const uint16_t* to_norm, const uint16_t* from_norm, uint32_t* words, uint16_t* scales) {
    std::memset(words, 0, kWordBytes);
    for (int e = 0; e < kNumRoutedExperts; ++e) {
        for (int c0 = 0; c0 < kHiddenSize; c0 += kScaleCols) {
            const Group    weight{matrix + size_t(e) * kHiddenSize, to_norm, from_norm, c0};
            const uint16_t b = best_scale(weight);
            scales[scale_at(e, c0)] = b;
            for (int j = 0; j < kScaleCols; ++j) {
                words[word_at(e, c0 + j)] |= static_cast<uint32_t>(nibble(weight(j), bf16_up(b)) + 8) << (4 * (e % kExperts));
            }
        }
    }
}
inline float weight_of(const uint32_t* words, const uint16_t* scales, int expert, int col) noexcept {
    const int q = static_cast<int>((words[word_at(expert, col)] >> (4 * (expert % kExperts))) & 15u) - 8;
    return static_cast<float>(q) * bf16_up(scales[scale_at(expert, col)]);
}
inline void logits_host(const uint32_t* words, const uint16_t* scales, const uint16_t* x, int rows, double* out /* [rows, 384] */) {
    for (int m = 0; m < rows; ++m) {
        for (int e = 0; e < kNumRoutedExperts; ++e) {
            double z = 0.0;
            for (int c = 0; c < kHiddenSize; ++c) z += double(bf16_up(x[size_t(m) * kHiddenSize + size_t(c)])) * weight_of(words, scales, e, c);
            out[size_t(m) * kNumRoutedExperts + size_t(e)] = z;
        }
    }
}

} // namespace ds41::guess_gate

#undef DS41_GUESS_GATE_HD
