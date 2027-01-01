#pragma once

// Guess for L+1 from the four mHC streams before FFN L and its normalized input.
// v = sum(w[k] * stream[k]) + w[4] * rms(streams) * input / norm(L).
// The full gate takes v / rms(v) * norm(L+1). The small gate already holds norm(L+1) / norm(L).
// tools/guess_mix/fit.py reproduces the table from 1,947 rows of answers to 12 original prompts.

#include "ds41_config.h"

#include <cmath>
#include <cstddef>

namespace ds41::guess_mix {

template <class T>
constexpr T output_norm(bool gate4, T here, T next) noexcept { return gate4 ? here : next; }

inline constexpr int kWeights = kHcMult + 1; // four streams and the input of layer L

struct Weights { float w[kWeights]; };

inline constexpr Weights kMix[kNumLayers - 1] = { // [L] for the guess of layer L+1
    {-0.13898f, 0.28182f, 0.11403f, -0.04752f, 0.46145f}, // 0 -> 1
    {0.22168f, -0.05246f, -0.03005f, 0.21936f, 0.40464f},
    {-0.05170f, 0.08053f, 0.07066f, 0.11459f, 0.67073f},
    {0.08730f, 0.13017f, -0.07584f, 0.00687f, 0.53307f},
    {0.11500f, -0.08843f, -0.01935f, 0.00276f, 0.83841f},
    {0.09285f, -0.01312f, 0.02617f, 0.02916f, 0.70876f}, // 5 -> 6
    {-0.12903f, 0.07748f, 0.11967f, 0.00255f, 0.93678f},
    {0.15659f, 0.15669f, 0.36154f, -0.10135f, 0.40271f},
    {-0.01307f, 0.13373f, 0.20878f, -0.19033f, 0.70313f},
    {0.00078f, 0.14141f, 0.15893f, -0.12870f, 0.65879f},
    {0.06758f, 0.10488f, 0.11228f, 0.07988f, 0.60332f}, // 10 -> 11
    {0.04998f, 0.16690f, 0.21794f, -0.13602f, 0.47573f},
    {0.05447f, 0.67988f, -0.05663f, -0.02638f, 0.71313f},
    {0.03529f, 0.00851f, 0.34428f, -0.11242f, 0.32776f},
    {0.11174f, 0.28005f, 0.17347f, 2.42720f, -0.03378f},
    {0.14690f, -0.09273f, 0.48395f, 0.34714f, -0.04645f}, // 15 -> 16
    {0.10267f, 0.02244f, 0.02762f, -0.01077f, 0.74197f},
    {0.15521f, 0.00433f, 0.10781f, 0.02829f, 0.57937f},
    {0.07297f, 0.79084f, -0.30829f, 1.06918f, 1.04368f},
    {0.87616f, -0.39519f, 0.17175f, 0.22214f, 0.33829f},
    {-0.01251f, -0.01252f, 0.00574f, 0.23360f, 0.85243f}, // 20 -> 21
    {0.10075f, -0.00865f, 0.05487f, 0.04636f, 0.76487f},
    {-0.24565f, 0.30568f, -0.15589f, 1.02655f, 0.98228f},
    {0.72518f, -0.07968f, 0.14663f, -0.18369f, 0.21368f},
    {0.41679f, 0.00232f, -0.04013f, -0.01472f, 0.50673f},
    {0.17811f, 0.02368f, 0.02261f, 0.02477f, 0.64476f}, // 25 -> 26
    {0.21120f, 0.12695f, 0.02253f, 0.26412f, 0.55496f},
    {0.15499f, -0.00337f, 0.02694f, 0.07283f, 0.65887f},
    {0.02340f, 0.16181f, 0.01739f, 0.18812f, 0.79223f},
    {0.04063f, -0.11731f, 0.03182f, 0.10608f, 0.84718f},
    {0.14718f, 0.09470f, -0.04777f, 0.39575f, 0.56557f}, // 30 -> 31
    {0.24365f, 0.51303f, 0.05795f, 0.01902f, 0.44231f},
    {-0.02047f, -0.11698f, 0.01268f, 0.11058f, 0.92853f},
    {0.10661f, 0.06889f, 0.02456f, 0.19408f, 0.64643f},
    {0.15431f, 0.39140f, -0.00584f, 0.50182f, 0.30502f},
    {0.24018f, 0.23263f, 0.07372f, 0.25084f, 0.34774f}, // 35 -> 36
    {-0.05260f, 0.11400f, -0.03053f, 0.11401f, 0.87871f},
    {-0.02816f, 0.24437f, -0.03756f, 0.13914f, 0.72303f},
    {-0.03087f, 0.13573f, -0.04281f, 0.21437f, 0.65292f},
};

// A state outside of these limits has no usable direction. The guess then reads the input of layer L.
inline constexpr float kMinMeanSquare = 1e-24f, kMaxMeanSquare = 1e32f, kMinNorm = 1e-12f;
// Nor has a mixture whose two parts, streams and input, cancel each other: the mean square of v has to be this share of the
// sum of theirs. The kernel gets it from sums in single precision.
inline constexpr float kMinShare = 1e-4f;

constexpr size_t bytes(int max_rows) noexcept { return static_cast<size_t>(max_rows) * kHiddenSize * 2u; } // BF16

// Host twin of rt_guess_mix_kernel for one row, in double precision.
inline void mix_host(const float* streams, const float* x, const float* norm_here, const float* norm_next, const Weights& mix,
                     float* out) {
    double sq = 0.0;
    for (int i = 0; i < kHcMult * kHiddenSize; ++i) sq += static_cast<double>(streams[i]) * streams[i];
    const double scale = mix.w[kHcMult] * std::sqrt(sq / (kHcMult * kHiddenSize));
    const auto input = [&](int c) { return std::fabs(norm_here[c]) > kMinNorm ? scale * x[c] / norm_here[c] : 0.0; };
    const auto at = [&](int c) {
        double v = 0.0;
        for (int k = 0; k < kHcMult; ++k) v += static_cast<double>(mix.w[k]) * streams[k * kHiddenSize + c];
        return v;
    };
    double parts = 0.0;
    sq = 0.0;
    for (int c = 0; c < kHiddenSize; ++c) {
        sq += (at(c) + input(c)) * (at(c) + input(c));
        parts += at(c) * at(c) + input(c) * input(c);
    }
    const double mean = sq / kHiddenSize;
    const bool   fine = mean > kMinMeanSquare && mean < kMaxMeanSquare && sq > kMinShare * parts;
    for (int c = 0; c < kHiddenSize; ++c) out[c] = fine ? static_cast<float>((at(c) + input(c)) / std::sqrt(mean) * norm_next[c]) : x[c];
}

} // namespace ds41::guess_mix
