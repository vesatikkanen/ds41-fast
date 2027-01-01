#pragma once
// What g16_token_list_kernel leaves for one row on one Spark, from known logits (tests only). The upper bounds of logit / T that
// decide what it reads are the true values plus a made-up slack of up to `loose` of their size.
// `poor`: the few more tokens that it reads are not the best of the others, which no result may depend on.
#include "ds41_token_list.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace token_list_model {

inline ds41::token_list::List make(const float* logits, int first, int last, const ds41::TokenRace& race, const ds41::FilteredDraw& winner,
                                   double loose = 0.0, bool poor = false) {
    using namespace ds41::token_list;
    List out{};
    if (winner.token < 0 || ds41::numeric_guard::score_faulted(winner.score)) return out;
    const double g = ds41::Philox4x32::gumbel_f64(race.seed, race.pos, static_cast<uint32_t>(winner.token));
    const double least = (winner.score - g) - (std::fabs(winner.score) + std::fabs(g)) * 0x1p-50;
    struct Best { double ub = -HUGE_VAL; int id = -1; int thread = 0; } more[256];
    std::vector<int> ids;
    for (int v = first; v < last; ++v) {
        const double t = static_cast<double>(logits[v]) * race.inv_temp;
        const uint32_t h = (static_cast<uint32_t>(v) ^ static_cast<uint32_t>(race.seed)) * 2654435761u;
        const double ub = std::isfinite(t) ? t + loose * std::fabs(t) * (h >> 16) / 65536.0 : HUGE_VAL;
        Best& mine = more[(v - first) % 256];
        if (!(ub < least)) ids.push_back(v);
        else if (poor ? mine.id < 0 || h % 3u == 0u : ub > mine.ub) mine = {poor ? h : ub, v, (v - first) % 256};
    }
    if (ids.size() > static_cast<size_t>(kMaxAhead)) return out;
    const size_t want = (ids.size() + kMinMore + 7u) & ~size_t{7};
    std::sort(std::begin(more), std::end(more), [](const Best& a, const Best& b) {
        if ((a.id < 0) != (b.id < 0)) return b.id < 0;
        return a.ub != b.ub ? a.ub > b.ub : a.thread < b.thread;
    });
    for (const Best& b : more) if (b.id >= 0 && ids.size() < want) ids.push_back(b.id);
    std::vector<ds41::RankedToken> read;
    for (int v : ids) {
        if (!std::isfinite(logits[v])) return out;
        read.push_back({logits[v], v, 0u});
    }
    std::sort(read.begin(), read.end(), ds41::ranks_ahead);
    out.n  = static_cast<int32_t>(std::min<size_t>(read.size(), kSize));
    out.ok = 1;
    for (int i = 0; i < out.n; ++i) { out.logit[i] = read[static_cast<size_t>(i)].logit; out.id[i] = read[static_cast<size_t>(i)].id; }
    return out;
}

} // namespace token_list_model
