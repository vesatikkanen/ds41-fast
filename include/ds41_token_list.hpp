#pragma once

// ============================================================================
// include/ds41_token_list.hpp - the best tokens of a row as the pass leaves them behind (DS41_FILTER_PASS_LIST), so that top_p,
// top_k and min_p need no second read of the LM head. No CUDA types: tests/test_token_list_host.cpp covers every decision here.
//
// The 4-bit head knows an upper bound of the score of every token (stage 1, ub1). Without the noise of the token that is an upper
// bound of logit / T. A token whose bound is below the winner's logit / T stands behind the winner. Every rank reads the exact
// BF16 rows of all the others in its cut of the vocabulary, and of a few more that look best. It keeps the kSize best of them.
//
// So the lists of all ranks together hold every token that stands ahead of the winner, with its exact logit. That is what the
// filters ask for: a winner stays if the mass ahead of it is below top_p of the total. The mass ahead is a full sum. The total is
// only known from below, by the tokens in the lists, and the border never falls when the total grows (TokenFilter::border). So a
// winner that stays by the lists stays by all logits, too. A winner that top_p throws out needs the true total: such a row still
// takes the full way.
// ============================================================================

#include "ds41_config.h"
#include "ds41_numeric_guard.hpp"
#include "ds41_sampler.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <type_traits>
#include <vector>

namespace ds41::token_list {

inline constexpr int kSize    = 24; // tokens of a row from each rank
inline constexpr int kMaxRows = 64; // of a pass, as for the 4-bit head
inline constexpr int kMaxRead = 128; // rows of the head read for one row of the pass, a multiple of 8
inline constexpr int kMaxAhead = kMaxRead - 8; // of them tokens that may stand ahead of the winner; with more the row has no list
inline constexpr int kMinMore = 4;  // tokens behind the winner that are read as well, at least

// SampleParams::top_k of a row whose lists rank 0 wants. It travels with the seed of the row in the decode command. The pass
// itself never filters, so nothing else reads top_k there.
inline constexpr int32_t kWanted = -1;
constexpr bool wanted(const SampleParams& p) noexcept { return p.top_k == kWanted && p.temperature > 0.0f; }

// On by default on resident multi-rank clusters (W in {3, 4}); opt-in on W <= 2.
inline bool env_enabled(int world_size) noexcept {
    const char* v = std::getenv("DS41_FILTER_PASS_LIST");
    return v && *v ? std::strcmp(v, "0") != 0 : (world_size == 3 || world_size == 4);
}

struct List { // of one row from one rank, best token first
    float   logit[kSize];
    int32_t id[kSize];   // in the whole vocabulary
    int32_t n;
    int32_t ok;          // 1: no token of this rank that can stand ahead of the winner was left out before the kSize best were taken
};
static_assert(sizeof(List) == 200u && std::is_trivially_copyable_v<List>);

struct View { // the lists of one row
    const List* first  = nullptr; // rank 0. nullptr: the pass left none
    int         stride = 0;       // to the next rank
    int         ranks  = 0;
};

// The tokens of all ranks in one order. The first `sure` of them are the best of the row (of those that `allowed` leaves), without
// a hole. `n` = 0: these lists do not settle anything.
struct Merged {
    RankedToken top[kSize * kWorldSize];
    int n = 0, sure = 0;

    Merged(const View& v, const uint32_t* allowed, const TokenRace& race, const FilteredDraw& winner) {
        if (v.first == nullptr || v.ranks < 1 || v.ranks > kWorldSize || winner.bad || winner.token < 0 ||
            numeric_guard::score_faulted(winner.score)) return;
        int all = 0;
        RankedToken w{0.0f, -1, 0u};
        for (int r = 0; r < v.ranks; ++r) {
            const List& l = v.first[r * v.stride];
            if (l.ok != 1 || l.n < 0 || l.n > kSize) return;
            for (int i = 0; i < l.n; ++i) {
                top[all++] = {l.logit[i], l.id[i], 0u};
                if (l.id[i] == winner.token) w = top[all - 1];
            }
        }
        // The winner of the pass must be there, with its score (the logarithm of the GPU may differ in the last digits).
        if (w.id < 0 || !(std::fabs(race.score(w.logit, w.id) - winner.score) <= 1e-9 * (1.0 + std::fabs(winner.score)))) return;
        for (int r = 0; r < v.ranks; ++r) { // a full list that does not reach the winner may lack a token ahead of it
            const List& l = v.first[r * v.stride];
            if (l.n == kSize && ranks_ahead({l.logit[kSize - 1], l.id[kSize - 1], 0u}, w)) return;
        }
        std::sort(top, top + all, ranks_ahead);
        for (int i = 0; i < all; ++i) {
            if (allowed != nullptr && ((allowed[top[i].id >> 5] >> (top[i].id & 31)) & 1u) == 0u) continue;
            if (!ranks_ahead(w, top[i])) ++sure; // up to the winner
            top[n++] = top[i];
        }
    }
};

// draw_filtered() from the lists: the same token and score, or token -1 if they are not enough. `kept`: room for the list.
inline FilteredDraw settle(const View& v, const uint32_t* allowed, const TokenRace& race, const TokenFilter& f,
                           const FilteredDraw& winner, std::vector<RankedToken>& kept) {
    const Merged m(v, allowed, race, winner);
    if (m.n == 0) return {};
    return settle_from_top(m.top, m.n, /*all=*/false, race, f, winner, kept, m.sure);
}

} // namespace ds41::token_list
