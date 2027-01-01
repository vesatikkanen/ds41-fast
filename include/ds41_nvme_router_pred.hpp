#pragma once

// ============================================================================
// include/ds41_nvme_router_pred.hpp — Which cold experts will the next layer read?
//
// NVMe expert offload (W <= 2). While layer L waits for its own cold experts, the GPU puts the normalized FFN input
// of layer L through the real router of layer L+1. The hidden state changes little from one layer to the next, so
// the top 6 of that guess mostly are the top 6 that layer L+1 will pick. The best guesses that are not in RAM go to
// the proxy thread, which reads their W13 bytes once the drive has nothing else to do.
//
// A guess is a hint to the drive and nothing more. Routing, weights, the expert cache directory and the output are
// the same with the predictor on, off, right or wrong.
//
// This header holds the rules that the kernel (`ds41_nvme_router_pred.cuh`) and its host twin share.
//
//   DS41_OFFLOAD_ROUTER_PRED       1 = on, 0 = off, 2 = at W=2 only while past requests do not name the missing experts, see
//                                  GuessSwitch. Default: 1 at W=1, 2 at W=2. No effect at W >= 3.
//   DS41_OFFLOAD_ROUTER_PRED_K     experts per layer to read ahead, 1..6. Default: 5 at W=1, 3 at W=2
//   DS41_OFFLOAD_ROUTER_PRED_SKIP  layers that do not predict, as "a-b,c". Default: none with _LEARN, else "0-1,15-16"
//   DS41_OFFLOAD_ROUTER_PRED_REACH 1 = the next layer only. 2 = the places of K that it leaves free go to guesses for the
//                                  layer after it, made with the router of that one. Default: 1
//   DS41_OFFLOAD_ROUTER_PRED_W2    1 = once W13 of all guesses for the next layer is read, read their W2 too.
//                                  Default: 1 at W=1, 0 at W=2
//   DS41_OFFLOAD_ROUTER_PRED_FIRST 0 = the guess is two kernels on the side stream. The scores are there 31 us after the
//                                  request, but the pick then finds the GPU full of resident experts and waits until they
//                                  are done, about 0.8 ms. 1 = both kernels in front of the resident experts. 2 = the
//                                  last block of the score kernel picks, so nothing waits. Default: 2, but 0 at W=2 with
//                                  DS41_OFFLOAD_ROUTER_PRED=1
//   DS41_OFFLOAD_ROUTER_PRED_GATE4 1 = guess with a 4-bit copy of the routers (ds41_guess_gate.hpp), about 39 MB for all of them,
//                                  one kernel that picks itself. Default: 0, but 1 at W=2 with DS41_OFFLOAD_ROUTER_PRED=2
//   DS41_OFFLOAD_ROUTER_PRED_LEARN 1 = add to a guess how far the last guesses for this layer were off, see Correction.
//                                  Default: 1 at W=1. Only there, and only with all scores
//   DS41_OFFLOAD_ROUTER_PRED_TILE  1 = correct each full-gate tile before the last block picks. Default: 0
//   DS41_OFFLOAD_ROUTER_PRED_MIX   1 = guess L+1 from the four residual streams (ds41_guess_mix.hpp). Default: 0
//   DS41_OFFLOAD_DOORBELL_FIRST    see doorbell_first_from() below
//
// Reads go in the order W13 of the next layer, its W2, W13 of the layer after. The drive has room for them: in half of
// the layers it had read all guesses and stood idle until the next request.
// ============================================================================

#include "ds41_config.h"
#include "ds41_guess_gate.hpp"
#include "ds41_nvme_offload_spec.hpp"
#include "ds41_tp2_cold_shield.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>

#ifdef __CUDACC__
#define DS41_ROUTER_PRED_HD __host__ __device__
#else
#define DS41_ROUTER_PRED_HD
#endif

namespace ds41::router_pred {

inline constexpr int      kMaxRows       = 16; // decode passes; wider ones have no idle drive to use
// Scores [kMaxRows, 384]. If the last CTA picks, its counter follows in a cache line of its own.
constexpr size_t raw_bytes(bool one_kernel) noexcept {
    return static_cast<size_t>(kMaxRows) * kNumRoutedExperts * sizeof(float) + (one_kernel ? 64u : 0u);
}
inline constexpr uint32_t kMaxCandidates = 6u;
inline constexpr int      kLastLayer     = kNumLayers - 2; // the last layer with a next one

// One node holds about half as many experts in RAM as each of two nodes, so more of a guess is cold there.
constexpr uint32_t default_candidates(int world_size) noexcept { return world_size == 1 ? 5u : 3u; }

enum class Start : uint8_t { Beside = 0, Front = 1, Fused = 2 }; // DS41_OFFLOAD_ROUTER_PRED_FIRST

struct Config {
    bool     enabled        = false;
    uint32_t max_candidates = 0u;
    uint64_t layers         = 0ULL; // bit L: layer L predicts layer L+1
    bool     two_layers     = false; // ... and L+2, if layer L+1 predicts as well
    bool     whole          = false; // read W2 ahead too
    Start    start          = Start::Beside;
    bool     gate4          = false; // DS41_OFFLOAD_ROUTER_PRED_GATE4
    bool     learn          = false; // DS41_OFFLOAD_ROUTER_PRED_LEARN
    bool     by_misses      = false; // DS41_OFFLOAD_ROUTER_PRED=2 on two nodes: see GuessSwitch
    bool     tile           = false;
    bool     mix            = false; // DS41_OFFLOAD_ROUTER_PRED_MIX

    constexpr bool one_kernel() const noexcept { return gate4 || start == Start::Fused; }

    constexpr bool predicts(int layer, int rows) const noexcept {
        return enabled && rows >= 1 && rows <= kMaxRows && layer >= 0 && layer <= kLastLayer &&
               ((layers >> layer) & 1ULL) != 0ULL;
    }
    constexpr bool predicts_second(int layer, int rows) const noexcept {
        return two_layers && predicts(layer, rows) && predicts(layer + 1, rows);
    }
    // The small gates lie in the order of the layers that are guessed.
    constexpr size_t gate4_index(int target) const noexcept {
        size_t n = 0u;
        for (int l = 0; l + 1 < target; ++l) n += static_cast<size_t>((layers >> l) & 1ULL);
        return n;
    }
    constexpr size_t gate4_layers() const noexcept { return gate4_index(kNumLayers); }
    constexpr uint64_t extra_bytes() const noexcept; // GPU memory of `gate4` and `learn`
};

// "0-1,15-16" -> bits 0, 1, 15 and 16. Returns false and leaves `out` alone if the text is anything else.
inline bool parse_layer_list(const char* text, uint64_t& out) noexcept {
    uint64_t mask = 0ULL;
    const char* p = text;
    const auto number = [&p](long& v) noexcept {
        if (*p < '0' || *p > '9') return false;
        char* end = nullptr;
        v = std::strtol(p, &end, 10);
        p = end;
        return v < kNumLayers;
    };
    while (*p != '\0') {
        long lo = 0, hi = 0;
        if (!number(lo)) return false;
        hi = lo;
        if (*p == '-') {
            ++p;
            if (!number(hi) || hi < lo) return false;
        }
        for (long l = lo; l <= hi; ++l) mask |= 1ULL << l;
        if (*p == ',') {
            ++p;
            if (*p == '\0') return false;
        } else if (*p != '\0') {
            return false;
        }
    }
    out = mask;
    return true;
}

// Without the correction layers 0, 1, 15 and 16 do not predict by default: the first two, and the two behind the second Engram
// layer (14).
inline constexpr uint64_t kDefaultSkip = (1ULL << 0) | (1ULL << 1) | (1ULL << 15) | (1ULL << 16);

inline Config resolve_config(int world_size, const char* on, const char* k, const char* skip,
                             const char* reach = nullptr, const char* w2 = nullptr,
                             const char* first = nullptr, const char* gate4 = nullptr,
                              const char* learn = nullptr, const char* tile = nullptr, const char* mix = nullptr) noexcept {
    const auto is_one = [](const char* v) noexcept { return v != nullptr && v[0] == '1' && v[1] == '\0'; };
    Config c{};
    if (!ds41::tp::uses_nvme_offload(world_size)) return c;
    const int mode = (on != nullptr && on[0] != '\0') ? std::atoi(on) : world_size;
    c.enabled   = mode != 0;
    c.by_misses = mode == 2 && world_size == 2;
    c.max_candidates = default_candidates(world_size);
    if (k != nullptr && k[0] >= '1' && k[0] <= static_cast<char>('0' + kMaxCandidates) && k[1] == '\0') {
        c.max_candidates = static_cast<uint32_t>(k[0] - '0');
    }
    // One node only: there all 384 real scores are in one buffer.
    c.learn = c.enabled && world_size == 1 && (learn == nullptr || learn[0] == '\0' || is_one(learn));
    uint64_t skipped = c.learn ? 0ULL : kDefaultSkip;
    if (skip != nullptr) (void)parse_layer_list(skip, skipped); // "" = skip none
    c.layers     = ((1ULL << (kLastLayer + 1)) - 1ULL) & ~skipped;
    if (c.layers == 0ULL) c.learn = false;
    if (c.by_misses && c.layers == 0ULL) c.enabled = c.by_misses = false; // no router may guess: past requests do it all
    c.two_layers = reach != nullptr && reach[0] == '2' && reach[1] == '\0';
    c.whole      = (w2 != nullptr && w2[0] != '\0') ? w2[0] == '1' && w2[1] == '\0' : world_size == 1;
    if (c.enabled && (world_size == 1 || c.by_misses)) c.start = Start::Fused;
    if (c.enabled && first != nullptr && first[0] >= '0' && first[0] <= '2' && first[1] == '\0') {
        c.start = static_cast<Start>(first[0] - '0');
    }
    c.mix = c.enabled && c.layers != 0ULL && is_one(mix);
    // No layer guesses: no small gates to allocate. GuessSwitch was measured with them.
    c.gate4 = c.enabled && c.layers != 0ULL && ((gate4 != nullptr && gate4[0] != '\0') ? is_one(gate4) : c.by_misses);
    c.tile = c.learn && c.start == Start::Fused && !c.gate4 && is_one(tile);
    return c;
}

// DS41_OFFLOAD_DOORBELL_FIRST=1, the default at W=1: a decode pass asks for its cold experts before its shared expert
// runs. The router then runs alone and not in one grid with W1/W3 of the shared expert: the request waited for all of
// that grid, about 105 us per layer at W=1 and 55 us at W=2. The shared expert follows the guess on the side stream,
// beside the resident experts and the wait for the drive. It may not start before the request is out, because its
// blocks fill the GPU and the small kernels in front of the request then wait for them. The kernels compute the same
// values in another order, so the bits are the same. Default 0 at W=2, where the late promotions and the cold experts
// beside the resident ones left no gain for prose. No effect at W >= 3.
inline bool doorbell_first_from(int world_size, const char* v) noexcept {
    return ds41::tp::uses_nvme_offload(world_size) &&
           ((v != nullptr && v[0] != '\0') ? std::atoi(v) != 0 : world_size == 1);
}

// `all_scores` = the real router leaves the scores of all experts, not only of those that can win.
inline Config config_from_env(int world_size, bool all_scores = true) noexcept {
    return resolve_config(world_size, std::getenv("DS41_OFFLOAD_ROUTER_PRED"),
                          std::getenv("DS41_OFFLOAD_ROUTER_PRED_K"), std::getenv("DS41_OFFLOAD_ROUTER_PRED_SKIP"),
                          std::getenv("DS41_OFFLOAD_ROUTER_PRED_REACH"), std::getenv("DS41_OFFLOAD_ROUTER_PRED_W2"),
                          std::getenv("DS41_OFFLOAD_ROUTER_PRED_FIRST"), std::getenv("DS41_OFFLOAD_ROUTER_PRED_GATE4"),
                          all_scores ? std::getenv("DS41_OFFLOAD_ROUTER_PRED_LEARN") : "0",
                          std::getenv("DS41_OFFLOAD_ROUTER_PRED_TILE"), std::getenv("DS41_OFFLOAD_ROUTER_PRED_MIX"));
}

// ---------------------------------------------------------------------------
// DS41_OFFLOAD_ROUTER_PRED=2, the default on two nodes: who guesses in the next decode pass
//
// The router of the next layer finds experts that no earlier request has read, the guess from past requests does not. But
// it costs a kernel per layer. So the router guesses only while steps miss experts and past requests do not name them: a
// prompt that comes again, or goes on like the last one, misses experts too, but there the free guess finds enough.
// `missing` and `named` are means over the last passes by the count of the cache directory and of the predictor, which runs
// all the time. No guess changes them, and they are the same on both nodes. If the nodes ever decide differently, only the
// reads ahead of one of them are other ones. Two bounds each, because every change needs graphs of its own.
// ---------------------------------------------------------------------------
inline constexpr float kRouterFrom  = 3.0f; // missing experts per step
inline constexpr float kRouterUntil = 1.5f;
inline constexpr float kNamedFrom   = 0.04f; // share of the missing experts that past requests name
inline constexpr float kNamedUntil  = 0.08f;

struct GuessSwitch {
    bool     router  = true; // a new server has seen no request to guess from
    uint64_t passes  = 0ULL, by_router = 0ULL, changes = 0ULL;

    bool next(float missing, float named, bool known) noexcept {
        if (known) router = missing > (router ? kRouterUntil : kRouterFrom) && named < (router ? kNamedUntil : kNamedFrom) * missing;
        return router;
    }
    void count(bool now) noexcept { // what the pass really had
        changes += passes > 0ULL && now != last_ ? 1ULL : 0ULL;
        last_ = now;
        ++passes;
        by_router += now ? 1ULL : 0ULL;
    }

private:
    bool last_ = true;
};

// ---------------------------------------------------------------------------
// DS41_OFFLOAD_ROUTER_PRED_LEARN: what the last guesses of this request missed
//
// Layer L+1 computes its real scores one layer after the guess for it. The difference of the two logits, as a mean over
// the rows of a pass, changes slowly from pass to pass: added to the next guess it names a third fewer wrong experts.
// It belongs to one request. `RunKey` gives every run of passes of one request a number of its own, a pass of several
// requests gets 0 and neither uses nor changes the error, and nothing of a request is left for the next one.
// ---------------------------------------------------------------------------
inline constexpr float kErrorKeep = 0.8f; // share of the old error that stays with every pass

struct Correction { // one block of GPU memory, all zero at the start
    float    error[kNumLayers][kNumRoutedExperts];   // running mean of real minus guessed logit
    float    guessed[kNumLayers][kNumRoutedExperts]; // mean logit of the last guess for a layer, without the error
    uint64_t error_key[kNumLayers];                  // request that `error` belongs to
    uint64_t guessed_seq[kNumLayers];                // cold-expert request of the layer in front when `guessed` was written
};

// Scores are sqrt(softplus(logit)), as the router kernels leave them.
DS41_ROUTER_PRED_HD inline float score_of(float z) noexcept { return sqrtf(z > 20.0f ? z : log1pf(expf(z))); }
DS41_ROUTER_PRED_HD inline float logit_of(float score) noexcept {
    const float sp = score * score;
    return sp > 20.0f ? sp : logf(fmaxf(expm1f(sp), 1e-30f));
}
DS41_ROUTER_PRED_HD inline float next_error(float old_error, bool known, float real, float guessed) noexcept {
    const float now = real - guessed;
    if (!(fabsf(now) < 1e4f)) return known ? old_error : 0.0f;
    return known ? kErrorKeep * old_error + (1.0f - kErrorKeep) * now : now;
}

constexpr uint64_t Config::extra_bytes() const noexcept {
    return (gate4 ? static_cast<uint64_t>(gate4_layers() * ds41::guess_gate::kLayerBytes) : 0ULL) +
           (learn ? static_cast<uint64_t>(sizeof(Correction)) : 0ULL);
}

class RunKey {
public:
    // Key of a decode pass, 0 = no correction. `row_slot(m)` = slot of the request that row m belongs to; for the row of a
    // draft fork that is the slot it was forked from.
    template <class RowSlot>
    uint64_t pass(RowSlot&& row_slot, const int32_t* positions, int rows, bool prefill) noexcept {
        bool one = !prefill && rows >= 1 && rows <= kMaxRows;
        const int slot = one ? row_slot(0) : -1;
        for (int m = 1; one && m < rows; ++m) one = row_slot(m) == slot;
        if (!one) {
            slot_ = -1;
            return 0ULL;
        }
        // The next pass of a request starts behind one to all rows of its last one.
        const int64_t at = positions[0];
        if (slot != slot_ || at <= at_ || at > at_ + rows_) ++key_;
        slot_ = slot;
        at_   = at;
        rows_ = rows;
        return key_;
    }
    void slot_changes_owner(int slot) noexcept { if (slot == slot_) slot_ = -1; }

private:
    uint64_t key_  = 0ULL;
    int64_t  at_   = 0;
    int      slot_ = -1, rows_ = 0;
};

// The order of the canonical router: higher biased score first, then the lower expert id.
DS41_ROUTER_PRED_HD constexpr bool ranks_before(float score_a, int32_t id_a, float score_b, int32_t id_b) noexcept {
    return score_a > score_b || (score_a == score_b && id_a < id_b);
}

// What a guess is worth by its place in the predicted top 6: -100 * log2(1 - hit rate). Offline the places hit
// 96, 90, 80 and 68 % of the time; 52 and 40 % for the last two follow from 71 % over all six. The sum over the rows
// of a pass is then the chance that at least one row needs the expert, and integers make it independent of the order.
DS41_ROUTER_PRED_HD constexpr uint32_t place_value(int place) noexcept {
    switch (place) {
        case 0:  return 464u;
        case 1:  return 332u;
        case 2:  return 232u;
        case 3:  return 164u;
        case 4:  return 106u;
        case 5:  return 74u;
        default: return 0u;
    }
}

// One number to compare experts by: larger value first, then the lower expert id. 0 means "no candidate".
DS41_ROUTER_PRED_HD constexpr uint32_t pack_key(uint32_t value, int32_t eid) noexcept {
    return value == 0u ? 0u : (value << 9) | static_cast<uint32_t>(kNumRoutedExperts - 1 - eid);
}
DS41_ROUTER_PRED_HD constexpr uint32_t key_eid(uint32_t key) noexcept {
    return static_cast<uint32_t>(kNumRoutedExperts - 1) - (key & 511u);
}
static_assert(kNumRoutedExperts <= 512 && uint64_t(kMaxRows) * place_value(0) < (1ULL << 23));

// Host twin of `correct_scores`: `raw` = guessed scores of `next` [rows, 384], `real` = scores of the layer in front as its
// router made them. `offset` = a fixed vector for this layer or null.
inline void correct_host(Correction& c, float* raw, const float* real, int rows, int next, uint64_t seq, uint64_t key,
                         const float* offset = nullptr) {
    const int  own    = next - 1;
    const bool update = key != 0ULL && c.guessed_seq[own] + 1ULL == seq;
    const bool known  = key != 0ULL && c.error_key[next] == key, known_own = c.error_key[own] == key;
    for (int e = 0; e < kNumRoutedExperts; ++e) {
        float z = 0.0f, r = 0.0f;
        for (int m = 0; m < rows; ++m) {
            z += logit_of(raw[size_t(m) * kNumRoutedExperts + size_t(e)]);
            r += logit_of(real[size_t(m) * kNumRoutedExperts + size_t(e)]);
        }
        const float n = static_cast<float>(rows);
        if (update) c.error[own][e] = next_error(c.error[own][e], known_own, r / n, c.guessed[own][e]);
        const float fixed = offset != nullptr ? offset[e] : 0.0f;
        c.guessed[next][e] = z / n + fixed;
        const float add = fixed + (known ? c.error[next][e] : 0.0f);
        if (add == 0.0f) continue;
        for (int m = 0; m < rows; ++m) {
            float& s = raw[size_t(m) * kNumRoutedExperts + size_t(e)];
            s = score_of(logit_of(s) + add);
        }
    }
    if (update) c.error_key[own] = key;
    c.guessed_seq[next] = seq;
}

// ---------------------------------------------------------------------------
// Host twin of `rt_nvme_predict_next_layer_cold_kernel`
// ---------------------------------------------------------------------------
struct Prediction {
    uint32_t count = 0u;
    uint32_t eids[kMaxCandidates]{}; // cold experts of the next layer, best guess first
};

// Top 6 of one row in rank order; the same set as the canonical router gives for these scores. -1 = no valid score.
inline void row_top6(const float* raw, const float* bias, int32_t (&top)[kTopK]) noexcept {
    bool used[kNumRoutedExperts]{};
    for (int32_t& slot : top) {
        float   best = -1e30f;
        int32_t id   = 1 << 29;
        for (int32_t e = 0; e < kNumRoutedExperts; ++e) {
            const float s = raw[e] + (bias != nullptr ? bias[e] : 0.0f);
            if (!used[e] && ranks_before(s, e, best, id)) {
                best = s;
                id   = e;
            }
        }
        slot = id < kNumRoutedExperts ? id : -1;
        if (slot >= 0) used[slot] = true;
    }
}

// `raw` = [rows, 384] router scores of layer L+1 on the state of layer L. `resident(eid)` = in RAM at layer L+1.
template <class Resident>
Prediction predict_host(const float* raw, const float* bias, int rows, uint32_t max_candidates, Resident&& resident,
                        const ds41::cold_shield::Rows& shield = {}) {
    uint32_t value[kNumRoutedExperts]{};
    for (int m = 0; m < rows && m < kMaxRows; ++m) {
        if (ds41::cold_shield::is_cut(m, shield.rows, shield.live)) continue;
        int32_t top[kTopK];
        row_top6(raw + static_cast<size_t>(m) * kNumRoutedExperts, bias, top);
        for (int k = 0; k < kTopK; ++k) {
            if (top[k] >= 0) value[top[k]] += place_value(k);
        }
    }
    Prediction p{};
    while (p.count < max_candidates && p.count < kMaxCandidates) {
        uint32_t best = 0u;
        for (int32_t e = 0; e < kNumRoutedExperts; ++e) {
            const uint32_t key = pack_key(value[e], e);
            if (key > best && !resident(static_cast<uint16_t>(e))) best = key;
        }
        if (best == 0u) break;
        p.eids[p.count++] = key_eid(best);
        value[key_eid(best)] = 0u;
    }
    return p;
}

// The hint of one layer: guesses for L+1, then those for L+2 in the places that are left. `kLayer2` marks the latter
// (kTp2DoorbellLookaheadLayer2). Returns the number of entries.
inline uint32_t merge_hint(const Prediction& next, const Prediction& second, uint32_t max_candidates, uint32_t kLayer2,
                           uint32_t (&out)[kMaxCandidates]) noexcept {
    uint32_t n = 0u;
    for (uint32_t i = 0u; i < next.count && n < max_candidates; ++i) out[n++] = next.eids[i];
    for (uint32_t i = 0u; i < second.count && n < max_candidates; ++i) out[n++] = second.eids[i] | kLayer2;
    return n;
}

} // namespace ds41::router_pred

#undef DS41_ROUTER_PRED_HD
