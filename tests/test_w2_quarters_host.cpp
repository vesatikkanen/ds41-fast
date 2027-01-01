// Host verification for 4-rank W2 grouping geometry and P3 route-aware post-swap scoring
// (`ds41::w2_group::quarters`, `swap_span`, `(k1, k2)` 2-pass radix sort, and `αΔV + βΔT - γΔR`):
//   1. Exhaustively sweeps all 8,192 second-chunk lengths (8,193..16,384 paired with 16,384)
//      through `select_pingpong_mode`, `plan_w2_direct_mr_bands`, and `quarters`, proving
//      geometric coverage rises from 4 to 1,760 (default bands) and 2,048 (10-band preference),
//      including decimal 32,000, 32,700, and the final pair of 128,000.
//   2. Models the exact GPU 2-pass stable counting sort (`key` -> `key2` -> `count2/scan/place2`
//      -> `count1/scan/place1`), bounded two-pass reverse-pick `rt_w2_group_free_first_kernel`
//      (`swap_span(l) = max(F1, A2)`), post-swap `rt_w2_group_judge_kernel` (`dV`, `dT`, `dR`),
//      and `rt_w2_group_settle_kernel`, verifying 100% bit-exact agreement with `w2_group_reference`
//      across 11 pair lengths (24,580..32,768), all 4 self ranks, topic mixtures, uniform 384-expert
//      routing (32,700, 32,768, 131,124 = 4x32,768), and adversarial A1-sorts-last routings.
//   3. Proves secondary routing key (`k2`) strictly improves visit/score consolidation when primary
//      buckets span group boundaries, preserves stability on all-equal ties, and handles degenerate
//      1-expert rows safely.
//   4. Verifies strict 0-ULP per-row FP32 reduction-order bit-exactness, fail-closed identity fallback
//      on score <= 0 / fault != 0 / already-clustered inputs, `DS41_PREFILL_W2_GROUP=0` exact bypass,
//      `Tables::in` layout invariants, and `kMapRevision == 3` `agreement_tag()` sensitivity.
#include "ds41_prefill_pingpong.hpp"
#include "ds41_prefill_w2_direct_mr_plan.hpp"
#include "ds41_prefill_w2_group.hpp"
#include "w2_group_reference.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace wg  = ds41::w2_group;
namespace pp  = ds41::pingpong;
namespace p16 = ds41::prefill_p16b;
namespace ref = w2_group_reference;

#define CHECK(...) do { if (!(__VA_ARGS__)) { \
    std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #__VA_ARGS__); std::exit(1); } } while (0)

namespace {

ref::HostCsr csr_of(const std::vector<std::array<int, 6>>& rows) {
    ref::HostCsr c;
    std::array<std::vector<std::pair<int32_t, uint8_t>>, ds41::kNumRoutedExperts> by_e;
    for (size_t r = 0; r < rows.size(); ++r) {
        auto six = rows[r];
        std::sort(six.begin(), six.end());
        for (uint8_t s = 0; s < 6; ++s) {
            by_e[static_cast<size_t>(six[s])].push_back({static_cast<int32_t>(r), s});
        }
    }
    c.offs.push_back(0);
    for (int e = 0; e < ds41::kNumRoutedExperts; ++e) {
        if (by_e[static_cast<size_t>(e)].empty()) continue;
        c.eids.push_back(e);
        for (const auto& [row, sl] : by_e[static_cast<size_t>(e)]) {
            c.rows.push_back(row);
            c.rw.push_back(0.125f + 0.05f * static_cast<float>(sl));
            c.slot.push_back(sl);
        }
        c.offs.push_back(static_cast<int32_t>(c.rows.size()));
    }
    return c;
}

std::vector<std::array<int, 6>> gen_uniform(int tot, int width, uint32_t seed) {
    std::mt19937 rng(seed);
    std::vector<std::array<int, 6>> rows(static_cast<size_t>(tot));
    for (int r = 0; r < tot; ++r) {
        (void)(rng() % 10u);
        for (int s = 0; s < 6; ++s) {
            do {
                rows[static_cast<size_t>(r)][static_cast<size_t>(s)] = static_cast<int>(rng() % static_cast<unsigned>(width));
            } while (std::find(rows[static_cast<size_t>(r)].begin(),
                               rows[static_cast<size_t>(r)].begin() + s,
                               rows[static_cast<size_t>(r)][static_cast<size_t>(s)]) !=
                     rows[static_cast<size_t>(r)].begin() + s);
        }
    }
    return rows;
}

std::vector<std::array<int, 6>> gen_topics(int tot, uint32_t seed) {
    std::mt19937 rng(seed);
    std::vector<std::array<int, 6>> rows(static_cast<size_t>(tot));
    for (int r = 0; r < tot; ++r) {
        const unsigned topic = std::array<unsigned, 10>{0, 1, 1, 2, 2, 2, 3, 3, 3, 3}[rng() % 10u];
        const unsigned from = topic * 96u;
        for (int s = 0; s < 6; ++s) {
            do {
                rows[static_cast<size_t>(r)][static_cast<size_t>(s)] = static_cast<int>(from + rng() % 96u);
            } while (std::find(rows[static_cast<size_t>(r)].begin(),
                               rows[static_cast<size_t>(r)].begin() + s,
                               rows[static_cast<size_t>(r)][static_cast<size_t>(s)]) !=
                     rows[static_cast<size_t>(r)].begin() + s);
        }
    }
    return rows;
}

// Exact host mirror of the full GPU pipeline in `ds41_prefill_w2_group.cuh`:
//   key -> key2 -> count2/scan/place2 -> count1/scan/place1 -> free_first (swap_span) -> judge -> settle -> pairs.
struct BoundedResult {
    ref::HostMap    map;
    wg::JudgeCounts counts{};
    int64_t         score           = 0;
    bool            accepted        = false;
    int             total_swaps     = 0;
    int             earlier_than_a2 = 0;
    bool            spare_underflow = false;
};

ref::HostMap gpu_mirror_sort_2pass(const wg::Layout& l, const ref::HostCsr& c, int self) {
    const int active = static_cast<int>(c.eids.size());
    const size_t places = static_cast<size_t>(l.places());
    const size_t strips_per_rank = wg::Tables::strips(static_cast<size_t>(l.own));

    std::vector<int32_t> key(places, wg::kNoKey);
    std::vector<int32_t> key2(places, wg::kNoKey);
    std::vector<int32_t> tmp(places, 0);
    std::vector<int32_t> order(places, 0);
    std::vector<int32_t> hist(static_cast<size_t>(l.world) * strips_per_rank * ds41::kNumRoutedExperts, 0);

    // rt_w2_group_key_kernel
    for (int i = 0; i < active; ++i) {
        const int ek = wg::expert_key(c.offs[static_cast<size_t>(i + 1)] - c.offs[static_cast<size_t>(i)], c.eids[static_cast<size_t>(i)]);
        for (int j = c.offs[static_cast<size_t>(i)]; j < c.offs[static_cast<size_t>(i + 1)]; ++j) {
            const size_t row = static_cast<size_t>(c.rows[static_cast<size_t>(j)]);
            key[row] = std::min(key[row], ek);
        }
    }
    // rt_w2_group_key2_kernel
    for (int i = 0; i < active; ++i) {
        const int ek = wg::expert_key(c.offs[static_cast<size_t>(i + 1)] - c.offs[static_cast<size_t>(i)], c.eids[static_cast<size_t>(i)]);
        for (int j = c.offs[static_cast<size_t>(i)]; j < c.offs[static_cast<size_t>(i + 1)]; ++j) {
            const size_t row = static_cast<size_t>(c.rows[static_cast<size_t>(j)]);
            if (ek > key[row]) key2[row] = std::min(key2[row], ek);
        }
    }

    auto run_scan = [&]() {
        std::array<int, ds41::kNumRoutedExperts> ekey;
        ekey.fill(wg::kNoKey);
        for (int i = 0; i < active; ++i) {
            ekey[static_cast<size_t>(c.eids[static_cast<size_t>(i)])] =
                wg::expert_key(c.offs[static_cast<size_t>(i + 1)] - c.offs[static_cast<size_t>(i)], c.eids[static_cast<size_t>(i)]);
        }
        for (int r = 0; r < l.world; ++r) {
            std::array<int, ds41::kNumRoutedExperts> rows_e{};
            for (int e = 0; e < ds41::kNumRoutedExperts; ++e) {
                int n = 0;
                for (size_t s = 0; s < strips_per_rank; ++s) {
                    const size_t idx = (static_cast<size_t>(r) * strips_per_rank + s) * ds41::kNumRoutedExperts + static_cast<size_t>(e);
                    const int v = hist[idx];
                    hist[idx] = n;
                    n += v;
                }
                rows_e[static_cast<size_t>(e)] = n;
            }
            for (int e = 0; e < ds41::kNumRoutedExperts; ++e) {
                int first = 0;
                for (int k = 0; k < ds41::kNumRoutedExperts; ++k) {
                    if (ekey[static_cast<size_t>(k)] < ekey[static_cast<size_t>(e)]) first += rows_e[static_cast<size_t>(k)];
                }
                for (size_t s = 0; s < strips_per_rank; ++s) {
                    const size_t idx = (static_cast<size_t>(r) * strips_per_rank + s) * ds41::kNumRoutedExperts + static_cast<size_t>(e);
                    hist[idx] += first;
                }
            }
        }
    };

    // Pass 1: count2 -> scan -> place2 into tmp
    std::fill(hist.begin(), hist.end(), 0);
    for (int r = 0; r < l.world; ++r) {
        const int live = l.live(r);
        for (size_t s = 0; s < strips_per_rank; ++s) {
            std::array<int, ds41::kNumRoutedExperts> cnt{};
            const size_t bidx = static_cast<size_t>(r) * strips_per_rank + s;
            for (int tid = 0; tid < wg::kStrip; ++tid) {
                const int i = static_cast<int>(s) * wg::kStrip + tid;
                if (i >= live) break;
                const int row = l.old_row(r, i);
                const int e = wg::key_expert_safe(wg::secondary_key(key[static_cast<size_t>(row)], key2[static_cast<size_t>(row)]));
                order[static_cast<size_t>(row)] = cnt[static_cast<size_t>(e)]++;
            }
            for (int e = 0; e < ds41::kNumRoutedExperts; ++e) hist[bidx * ds41::kNumRoutedExperts + static_cast<size_t>(e)] = cnt[static_cast<size_t>(e)];
        }
    }
    run_scan();
    for (int r = 0; r < l.world; ++r) {
        const int live = l.live(r);
        for (size_t s = 0; s < strips_per_rank; ++s) {
            const size_t bidx = static_cast<size_t>(r) * strips_per_rank + s;
            for (int tid = 0; tid < wg::kStrip; ++tid) {
                const int i = static_cast<int>(s) * wg::kStrip + tid;
                if (i >= live) break;
                const int row = l.old_row(r, i);
                const int e = wg::key_expert_safe(wg::secondary_key(key[static_cast<size_t>(row)], key2[static_cast<size_t>(row)]));
                const int to = order[static_cast<size_t>(row)] + hist[bidx * ds41::kNumRoutedExperts + static_cast<size_t>(e)];
                tmp[static_cast<size_t>(r) * static_cast<size_t>(l.own) + static_cast<size_t>(to)] = i;
            }
        }
    }

    // Pass 2: count1 -> scan -> place1 reading from tmp
    std::fill(hist.begin(), hist.end(), 0);
    for (int r = 0; r < l.world; ++r) {
        const int live = l.live(r);
        for (size_t s = 0; s < strips_per_rank; ++s) {
            std::array<int, ds41::kNumRoutedExperts> cnt{};
            const size_t bidx = static_cast<size_t>(r) * strips_per_rank + s;
            for (int tid = 0; tid < wg::kStrip; ++tid) {
                const int i = static_cast<int>(s) * wg::kStrip + tid;
                if (i >= live) break;
                const int src_i = tmp[static_cast<size_t>(r) * static_cast<size_t>(l.own) + static_cast<size_t>(i)];
                const int row = l.old_row(r, src_i);
                const int e = wg::key_expert_safe(key[static_cast<size_t>(row)]);
                order[static_cast<size_t>(row)] = cnt[static_cast<size_t>(e)]++;
            }
            for (int e = 0; e < ds41::kNumRoutedExperts; ++e) hist[bidx * ds41::kNumRoutedExperts + static_cast<size_t>(e)] = cnt[static_cast<size_t>(e)];
        }
    }
    run_scan();

    ref::HostMap out;
    out.new_of.assign(places, -1);
    out.old_of.assign(places, -1);
    out.own.assign(static_cast<size_t>(l.own), 0);
    for (int r = 0; r < l.world; ++r) {
        const int live = l.live(r);
        for (size_t s = 0; s < strips_per_rank; ++s) {
            const size_t bidx = static_cast<size_t>(r) * strips_per_rank + s;
            for (int tid = 0; tid < wg::kStrip; ++tid) {
                const int i = static_cast<int>(s) * wg::kStrip + tid;
                if (i >= l.own) break;
                if (i >= live) {
                    out.old_of[static_cast<size_t>(l.new_row(r, i))] = -1;
                    if (r == self) out.own[static_cast<size_t>(i)] = i;
                    continue;
                }
                const int src_i = tmp[static_cast<size_t>(r) * static_cast<size_t>(l.own) + static_cast<size_t>(i)];
                const int row = l.old_row(r, src_i);
                const int e = wg::key_expert_safe(key[static_cast<size_t>(row)]);
                const int to = order[static_cast<size_t>(row)] + hist[bidx * ds41::kNumRoutedExperts + static_cast<size_t>(e)];
                const int now = l.new_row(r, to);
                out.new_of[static_cast<size_t>(row)] = now;
                out.old_of[static_cast<size_t>(now)] = row;
                if (r == self) out.own[static_cast<size_t>(to)] = src_i;
            }
        }
    }
    return out;
}

BoundedResult make_quarters_bounded(const wg::Layout& l, const ref::HostCsr& c, int self, int least,
                                    int64_t min_score = wg::kMinQuarterScore, bool inject_fault = false) {
    BoundedResult out;
    out.map = gpu_mirror_sort_2pass(l, c, self);
    const int last = l.to[3].stride;
    const int span = wg::swap_span(l);
    const int a2_start = l.own - last - l.to[2].stride;

    for (int r = 0; r < l.world; ++r) {
        std::vector<int> pick0, pick1;
        pick0.reserve(static_cast<size_t>(last));
        pick1.reserve(static_cast<size_t>(span));
        for (int k = 0; k < last; ++k) {
            const int place = l.own - 1 - k;
            if (out.map.old_of[static_cast<size_t>(l.new_row(r, place))] < l.from[1].first) {
                pick0.push_back(place);
            }
        }
        for (int k = 0; k < span; ++k) {
            const int place = l.own - 1 - last - k;
            if (out.map.old_of[static_cast<size_t>(l.new_row(r, place))] >= l.from[1].first) {
                pick1.push_back(place);
            }
        }
        if (pick1.size() < pick0.size()) out.spare_underflow = true;
        const size_t swaps = std::min(pick0.size(), pick1.size());
        out.total_swaps += static_cast<int>(swaps);
        for (size_t k = 0; k < swaps; ++k) {
            const int a = pick0[k];
            const int b = pick1[k];
            if (b < a2_start) ++out.earlier_than_a2;
            const int na = l.new_row(r, a);
            const int nb = l.new_row(r, b);
            std::swap(out.map.old_of[static_cast<size_t>(na)], out.map.old_of[static_cast<size_t>(nb)]);
            out.map.new_of[static_cast<size_t>(out.map.old_of[static_cast<size_t>(na)])] = na;
            out.map.new_of[static_cast<size_t>(out.map.old_of[static_cast<size_t>(nb)])] = nb;
            if (r == self) std::swap(out.map.own[static_cast<size_t>(a)], out.map.own[static_cast<size_t>(b)]);
        }
    }
    if (inject_fault) out.spare_underflow = true;
    // Independent mirror of rt_w2_group_judge_kernel (256-thread / 8-warp ballot accumulation + 16-bit sg_mask).
    wg::JudgeCounts gpu_jc{};
    for (size_t e = 0; e < c.eids.size(); ++e) {
        int was_cnt[wg::kMaxGroups]{}, now_cnt[wg::kMaxGroups]{};
        uint32_t sg_mask = 0u;
        const int lo = c.offs[e], hi = c.offs[e + 1];
        for (int base = lo; base < hi; base += wg::kStrip) {
            for (int warp = 0; warp < wg::kStrip / 32; ++warp) {
                uint32_t warp_sg = 0u;
                uint32_t wb[wg::kMaxGroups]{}, nb[wg::kMaxGroups]{};
                for (int lane = 0; lane < 32; ++lane) {
                    const int j = base + warp * 32 + lane;
                    if (j >= hi) continue;
                    const int row = c.rows[static_cast<size_t>(j)];
                    const int s = wg::Layout::range(l.from, l.n_from, row);
                    const int g = l.group(out.map.new_of[static_cast<size_t>(row)]);
                    wb[s] |= 1u << lane;
                    nb[g] |= 1u << lane;
                    warp_sg |= 1u << (g * wg::kMaxGroups + s);
                }
                for (int k = 0; k < wg::kMaxGroups; ++k) {
                    was_cnt[k] += __builtin_popcount(wb[k]);
                    now_cnt[k] += __builtin_popcount(nb[k]);
                }
                sg_mask |= warp_sg;
            }
        }
        int v_was = 0, v_now = 0, t_was = 0, t_now = 0;
        for (int k = 0; k < wg::kMaxGroups; ++k) {
            v_was += was_cnt[k] > 0;
            v_now += now_cnt[k] > 0;
            t_was += (was_cnt[k] + 127) / 128;
            t_now += (now_cnt[k] + 127) / 128;
        }
        gpu_jc.dv += v_was - v_now;
        gpu_jc.dt += t_was - t_now;
        gpu_jc.dr += __builtin_popcount(sg_mask) - v_was;
    }
    const auto ref_jc = ref::judge_quarters(l, c, out.map);
    CHECK(gpu_jc.dv == ref_jc.dv && gpu_jc.dt == ref_jc.dt && gpu_jc.dr == ref_jc.dr);
    out.counts = gpu_jc;
    out.score  = wg::quarters_score(out.counts.dv, out.counts.dt, out.counts.dr);
    out.accepted = !out.spare_underflow && wg::quarters_accept(out.counts.dv, out.counts.dt, out.counts.dr, least, min_score);
    if (!out.accepted) {
        std::iota(out.map.new_of.begin(), out.map.new_of.end(), 0);
        std::iota(out.map.old_of.begin(), out.map.old_of.end(), 0);
        std::iota(out.map.own.begin(), out.map.own.end(), 0);
    }
    ref::place_pairs(l, c, out.map);
    return out;
}

std::array<int, 4> pair_parts_for(int m1, int m2) {
    auto split_chunk = [](int m) -> std::pair<int, int> {
        pp::PingPongConfig cfg{};
        cfg.total_tokens            = m;
        cfg.world_size              = 4;
        cfg.sp_active               = true;
        cfg.worst_rank_free_mib     = 64000;
        cfg.hard_ram_floor_mib      = 3072;
        cfg.runtime_checks_scratch  = true;
        cfg.h16_asym_split          = true;
        cfg.paired_32k_chunk        = true;
        const auto sel = pp::select_pingpong_mode(cfg);
        CHECK(sel.split.valid);
        return {sel.split.a_tokens, sel.split.b_tokens};
    };
    const auto [a1, b1] = split_chunk(m1);
    const auto [a2, b2] = split_chunk(m2);
    return {a1, b1, a2, b2};
}

// Verify strict 0-ULP bit-exactness of per-row FP32 reduction order (shared prefix + slots 0..5 +
// rank-pair tree RN(RN(r0+r1)+RN(r2+r3))) through the grouped permutation + inverse `own` store.
void verify_zero_ulp_reduction(const wg::Layout& l, const ref::HostCsr& c, const ref::HostMap& m, int self) {
    const int n_rows = l.rows;
    const auto shared_val = [](int rank, int orig_row) -> float {
        return 0.125f * static_cast<float>((orig_row * 17 + rank * 31) % 97 - 48);
    };
    const auto expert_val = [](int rank, int eid, int orig_row, float rw) -> float {
        return rw * static_cast<float>(((orig_row * 13 + eid * 7 + rank * 23) % 113) - 56) * 0.0625f;
    };

    // Baseline: identity order (shared prefix + slots 0..5 in exact slot order per rank).
    std::array<std::vector<float>, 4> base_per_rank;
    for (int r = 0; r < 4; ++r) {
        base_per_rank[static_cast<size_t>(r)].resize(static_cast<size_t>(n_rows));
        for (int row = 0; row < n_rows; ++row) {
            base_per_rank[static_cast<size_t>(r)][static_cast<size_t>(row)] = shared_val(r, row);
        }
        // Accumulate strictly in slot order 0..5 (matching W2 canonical ticket order).
        std::vector<std::array<float, 6>> slot_contrib(static_cast<size_t>(n_rows));
        for (size_t i = 0; i < c.eids.size(); ++i) {
            const int eid = c.eids[i];
            for (int j = c.offs[i]; j < c.offs[i + 1]; ++j) {
                const int row = c.rows[static_cast<size_t>(j)];
                const uint8_t sl = c.slot[static_cast<size_t>(j)];
                slot_contrib[static_cast<size_t>(row)][sl] = expert_val(r, eid, row, c.rw[static_cast<size_t>(j)]);
            }
        }
        for (int row = 0; row < n_rows; ++row) {
            float acc = base_per_rank[static_cast<size_t>(r)][static_cast<size_t>(row)];
            for (int sl = 0; sl < 6; ++sl) acc += slot_contrib[static_cast<size_t>(row)][static_cast<size_t>(sl)];
            base_per_rank[static_cast<size_t>(r)][static_cast<size_t>(row)] = acc;
        }
    }

    // Grouped: W2 computes into new_row positions from grouped CSR (m.row13, m.row2, m.rw, m.slot),
    // then inverse-store `m.own` scatters `self`'s local places back to original places.
    std::array<std::vector<float>, 4> grp_per_rank;
    for (int r = 0; r < 4; ++r) {
        grp_per_rank[static_cast<size_t>(r)].resize(static_cast<size_t>(n_rows));
        for (int new_row = 0; new_row < n_rows; ++new_row) {
            const int orig_row = m.old_of[static_cast<size_t>(new_row)];
            grp_per_rank[static_cast<size_t>(r)][static_cast<size_t>(new_row)] = shared_val(r, orig_row);
        }
        std::vector<std::array<float, 6>> slot_contrib(static_cast<size_t>(n_rows));
        for (size_t i = 0; i < c.eids.size(); ++i) {
            const int eid = c.eids[i];
            for (int g = 0; g < 4; ++g) {
                const int lo = m.bounds[static_cast<size_t>(g * ds41::kNumRoutedExperts) + i];
                const int hi = m.bounds[static_cast<size_t>((g + 1) * ds41::kNumRoutedExperts) + i];
                for (int k = lo; k < hi; ++k) {
                    const int orig_row = m.row13[static_cast<size_t>(k)];
                    const int new_row  = m.row2[static_cast<size_t>(k)];
                    const uint8_t sl   = m.slot[static_cast<size_t>(k)];
                    slot_contrib[static_cast<size_t>(new_row)][sl] = expert_val(r, eid, orig_row, m.rw[static_cast<size_t>(k)]);
                }
            }
        }
        for (int new_row = 0; new_row < n_rows; ++new_row) {
            float acc = grp_per_rank[static_cast<size_t>(r)][static_cast<size_t>(new_row)];
            for (int sl = 0; sl < 6; ++sl) acc += slot_contrib[static_cast<size_t>(new_row)][static_cast<size_t>(sl)];
            grp_per_rank[static_cast<size_t>(r)][static_cast<size_t>(new_row)] = acc;
        }
    }

    // Reduce-scatter across 4 ranks for `self`, storing via `m.own[place]` back to original places.
    std::vector<float> got_self(static_cast<size_t>(l.own), 0.0f);
    for (int place = 0; place < l.own; ++place) {
        const int new_row = l.new_row(self, place);
        const float r0 = grp_per_rank[0][static_cast<size_t>(new_row)];
        const float r1 = grp_per_rank[1][static_cast<size_t>(new_row)];
        const float r2 = grp_per_rank[2][static_cast<size_t>(new_row)];
        const float r3 = grp_per_rank[3][static_cast<size_t>(new_row)];
        const float reduced = (r0 + r1) + (r2 + r3);
        got_self[static_cast<size_t>(m.own[static_cast<size_t>(place)])] = reduced;
    }

    for (int orig_place = 0; orig_place < l.own; ++orig_place) {
        const int orig_row = l.old_row(self, orig_place);
        const float want = (base_per_rank[0][static_cast<size_t>(orig_row)] + base_per_rank[1][static_cast<size_t>(orig_row)]) +
                           (base_per_rank[2][static_cast<size_t>(orig_row)] + base_per_rank[3][static_cast<size_t>(orig_row)]);
        const float got = got_self[static_cast<size_t>(orig_place)];
        uint32_t wb = 0, gb = 0;
        std::memcpy(&wb, &want, sizeof(wb));
        std::memcpy(&gb, &got, sizeof(gb));
        CHECK(wb == gb); // strict 0-ULP bit-exact!
    }
}

void test_geometry_sweep_8192() {
    constexpr size_t kCap12M = 12u << 20;
    constexpr int    kH      = ds41::kHiddenSize;

    const auto run_sweep = [&](int pref_bands) {
        int band_ok = 0, old_ok = 0, new_ok = 0;
        bool saw_32000 = false, saw_32700 = false, saw_128000_tail = false;
        for (int m2 = 8193; m2 <= 16384; ++m2) {
            const auto parts = pair_parts_for(16384, m2);
            bool all_512_nopad = true;
            for (int n : parts) {
                const auto p = p16::plan_w2_direct_mr_bands(n, kH, kCap12M, 0, 0, pref_bands, -1, 4);
                if (!p.valid || p.band_cols != wg::kBandTiles * 256 || p.pad_zero_count != 0) {
                    all_512_nopad = false;
                    break;
                }
            }
            if (!all_512_nopad) continue;
            ++band_ok;
            const int s0 = parts[0] / 4, s2 = parts[2] / 4, s3 = parts[3] / 4;
            const bool old_guard = (parts[0] % 4 == 0 && parts[1] % 4 == 0 && parts[2] % 4 == 0 && parts[3] % 4 == 0) &&
                                   (s2 >= s0) && (s2 + s3 <= wg::kMaxTail);
            if (old_guard) ++old_ok;
            const auto lay = wg::quarters(parts, 4);
            if (lay.world == 4) {
                ++new_ok;
                if (16384 + m2 == 32000) saw_32000 = true;
                if (16384 + m2 == 32700) saw_32700 = true;
                if (m2 == 13312) saw_128000_tail = true; // 128000 = 3 * 32768 + 16384 + 13312
            }
        }
        CHECK(old_ok == 4);
        CHECK(new_ok == band_ok);
        CHECK(saw_32000);
        CHECK(saw_32700);
        CHECK(saw_128000_tail);
        return new_ok;
    };

    const int auto_cov = run_sweep(0);
    const int b10_cov  = run_sweep(10);
    CHECK(auto_cov == 1760);
    CHECK(b10_cov == 2048);
}

void test_uniform_and_128k_unlock() {
    // Verify uniform 384-expert routing at 32,700, 32,768, and 131,124 (4 pairs of 32,768):
    // Under the naive <300 visit cliff all of these fell back to identity (0 visits/tiles saved).
    // Under P3 route-aware post-swap scoring they unlock real visit + tile savings with 0-ULP parity.
    for (const int tot : {32700, 32768}) {
        const auto parts = pair_parts_for(16384, tot - 16384);
        const auto l = wg::quarters(parts, 4);
        CHECK(l.world == 4 && l.rows == tot);
        const auto rows = gen_uniform(tot, ds41::kNumRoutedExperts, static_cast<uint32_t>(90 + tot));
        const auto c = csr_of(rows);
        for (int self = 0; self < 4; ++self) {
            int want_saved = 0;
            wg::JudgeCounts want_jc{};
            const auto want = ref::make_quarters(l, c, self, wg::kMinSavedVisits, &want_saved, &want_jc);
            const auto got  = make_quarters_bounded(l, c, self, wg::kMinSavedVisits);
            CHECK(!got.spare_underflow);
            CHECK(got.accepted);
            CHECK(got.counts.dv == want_jc.dv && got.counts.dt == want_jc.dt && got.counts.dr == want_jc.dr);
            CHECK(got.counts.dv == want_saved);
            // Previously rejected (< 300), now accepted with positive post-swap net score!
            CHECK(got.counts.dv >= 120 && got.counts.dv < 300);
            CHECK(got.counts.dt > 0);
            CHECK(got.score > 0);
            CHECK(ref::check_map(l, c, got.map, self).empty());
            CHECK(!ref::first_part_in_last_set(l, got.map));
            CHECK(got.map.new_of == want.new_of && got.map.old_of == want.old_of &&
                  got.map.own == want.own && got.map.bounds == want.bounds &&
                  got.map.row13 == want.row13 && got.map.row2 == want.row2 &&
                  got.map.rw == want.rw && got.map.slot == want.slot);
            if (self == 0) verify_zero_ulp_reduction(l, c, got.map, self);
        }
    }

    // 131,124 cold prefill = 4 full 32,768 pairs (+ 52-row standalone suffix outside quarters).
    const auto l32k = wg::quarters(pair_parts_for(16384, 16384), 4);
    int total_uni_dv = 0, total_uni_dt = 0;
    int total_top_dv = 0, total_top_dt = 0;
    for (int pair_idx = 0; pair_idx < 4; ++pair_idx) {
        const auto c_uni = csr_of(gen_uniform(32768, ds41::kNumRoutedExperts, 1000u + static_cast<uint32_t>(pair_idx)));
        const auto g_uni = make_quarters_bounded(l32k, c_uni, pair_idx, wg::kMinSavedVisits);
        CHECK(g_uni.accepted && g_uni.score > 0 && ref::check_map(l32k, c_uni, g_uni.map, pair_idx).empty());
        total_uni_dv += g_uni.counts.dv;
        total_uni_dt += g_uni.counts.dt;

        const auto c_top = csr_of(gen_topics(32768, 2000u + static_cast<uint32_t>(pair_idx)));
        const auto g_top = make_quarters_bounded(l32k, c_top, pair_idx, wg::kMinSavedVisits);
        CHECK(g_top.accepted && g_top.score > 0 && ref::check_map(l32k, c_top, g_top.map, pair_idx).empty());
        total_top_dv += g_top.counts.dv;
        total_top_dt += g_top.counts.dt;
    }
    CHECK(total_uni_dv >= 500 && total_uni_dt > 0);
    CHECK(total_top_dv >= 3400 && total_top_dt >= 1800);
}

void test_bounded_equivalence_and_adversarial() {
    const std::array<int, 12> totals = {
        24580, 25600, 26624, 28672, 29696, 32000, 32700, 32752, 32756, 32760, 32764, 32768};

    // 1. Natural 4-topic distribution across all 12 pair sizes and all 4 ranks.
    for (int tot : totals) {
        const auto parts = pair_parts_for(16384, tot - 16384);
        const auto l = wg::quarters(parts, 4);
        CHECK(l.world == 4 && l.rows == tot);

        const auto c = csr_of(gen_topics(tot, static_cast<uint32_t>(90 + tot)));
        for (int self = 0; self < 4; ++self) {
            int want_saved = 0;
            wg::JudgeCounts want_jc{};
            const auto want = ref::make_quarters(l, c, self, wg::kMinSavedVisits, &want_saved, &want_jc);
            const auto got  = make_quarters_bounded(l, c, self, wg::kMinSavedVisits);
            CHECK(!got.spare_underflow && got.accepted);
            CHECK(got.counts.dv == want_saved && got.counts.dt == want_jc.dt && got.counts.dr == want_jc.dr);
            CHECK(got.counts.dv >= 600 && got.counts.dt >= 250 && got.score > 0);
            CHECK(ref::check_map(l, c, got.map, self).empty());
            CHECK(!ref::first_part_in_last_set(l, got.map));
            CHECK(got.map.new_of == want.new_of && got.map.old_of == want.old_of &&
                  got.map.own == want.own && got.map.bounds == want.bounds &&
                  got.map.row13 == want.row13 && got.map.row2 == want.row2 &&
                  got.map.rw == want.rw && got.map.slot == want.slot);
        }
    }

    // 2. Adversarial A1-sorts-last stress test: A1 rows get experts {0..5} (most frequent),
    //    every remaining row t gets 6 + (6*t + j) % 378 so A1 sorts into the very last places (B2).
    //    Forces earlier-than-A2 picks whenever A2 < F1!
    for (int tot : totals) {
        const auto parts = pair_parts_for(16384, tot - 16384);
        const auto l = wg::quarters(parts, 4);
        CHECK(l.world == 4 && l.rows == tot);

        std::vector<std::array<int, 6>> rows(static_cast<size_t>(tot));
        for (int r = 0; r < tot; ++r) {
            if (r < parts[0]) {
                rows[static_cast<size_t>(r)] = {0, 1, 2, 3, 4, 5};
            } else {
                const int t = r - parts[0];
                for (int j = 0; j < 6; ++j) {
                    rows[static_cast<size_t>(r)][static_cast<size_t>(j)] = 6 + (6 * t + j) % 378;
                }
            }
        }
        const auto c = csr_of(rows);
        for (int self = 0; self < 4; ++self) {
            int want_saved = 0;
            wg::JudgeCounts want_jc{};
            const auto want = ref::make_quarters(l, c, self, 1, &want_saved, &want_jc);
            const auto got  = make_quarters_bounded(l, c, self, 1);
            CHECK(!got.spare_underflow);
            CHECK(got.counts.dv == want_saved && got.counts.dt == want_jc.dt && got.counts.dr == want_jc.dr);
            CHECK(ref::check_map(l, c, got.map, self).empty());
            CHECK(!ref::first_part_in_last_set(l, got.map));
            CHECK(got.map.new_of == want.new_of && got.map.old_of == want.old_of &&
                  got.map.own == want.own && got.map.bounds == want.bounds &&
                  got.map.row13 == want.row13 && got.map.row2 == want.row2 &&
                  got.map.rw == want.rw && got.map.slot == want.slot);
            if (tot == 32000 && self == 0) CHECK(got.earlier_than_a2 == 512 && got.accepted);
            if (tot == 24580 && self == 0) CHECK(got.earlier_than_a2 == 4100 && got.total_swaps == 4100);
            if (tot >= 32756 && self == 0) CHECK(got.earlier_than_a2 == 0);
        }
    }
}

void test_secondary_key_and_fallback_edges() {
    const auto l = wg::quarters({9216, 7168, 9216, 7168}, 4);

    // 1. Secondary key strictly beats single-key when a large primary-key bucket spans multiple groups:
    //    16,384 rows share rarest anchor expert 0 (spanning groups 0 and 1), while their other 5 experts
    //    come from two interleaved subtopics A={1..5} and B={6..10} whose global counts (~18,022) exceed 16,384.
    {
        std::vector<std::array<int, 6>> rows(32768);
        for (int r = 0; r < 32768; ++r) {
            const int sub = r & 1; // interleaved across all 4 parts and all 4 ranks
            if ((r & 2) == 0) {
                // 16,384 rows across all 4 parts: expert 0 (count 16,384) + subtopic A {1..5} or B {6..10}.
                if (sub == 0) rows[static_cast<size_t>(r)] = {0, 1, 2, 3, 4, 5};
                else          rows[static_cast<size_t>(r)] = {0, 6, 7, 8, 9, 10};
            } else {
                // 16,384 rows across all 4 parts: 8,192 A-heavy + 8,192 B-heavy so every expert in 1..10
                // has count ~18,022 > 16,384 (making expert 0 strictly k1 for all 16,384 rows above!).
                if (sub == 0) {
                    const int b_ex = 6 + ((r >> 2) % 5);
                    rows[static_cast<size_t>(r)] = {1, 2, 3, 4, 5, b_ex};
                } else {
                    const int a_ex = 1 + ((r >> 2) % 5);
                    rows[static_cast<size_t>(r)] = {6, 7, 8, 9, 10, a_ex};
                }
            }
        }
        const auto c = csr_of(rows);
        // Compute single-key k1-only order (including free_first swaps) for apples-to-apples comparison.
        std::vector<int32_t> k1(32768, wg::kNoKey);
        for (size_t i = 0; i < c.eids.size(); ++i) {
            const int ek = wg::expert_key(c.offs[i + 1] - c.offs[i], c.eids[i]);
            for (int j = c.offs[i]; j < c.offs[i + 1]; ++j) k1[static_cast<size_t>(c.rows[static_cast<size_t>(j)])] = std::min(k1[static_cast<size_t>(c.rows[static_cast<size_t>(j)])], ek);
        }
        ref::HostMap m_k1;
        m_k1.new_of.assign(32768, -1);
        m_k1.old_of.assign(32768, -1);
        m_k1.own.assign(8192, 0);
        for (int r = 0; r < 4; ++r) {
            std::vector<int> at(8192);
            std::iota(at.begin(), at.end(), 0);
            std::stable_sort(at.begin(), at.end(), [&](int a, int b) {
                return k1[static_cast<size_t>(l.old_row(r, a))] < k1[static_cast<size_t>(l.old_row(r, b))];
            });
            for (int i = 0; i < 8192; ++i) {
                const int from = at[static_cast<size_t>(i)];
                m_k1.new_of[static_cast<size_t>(l.old_row(r, from))] = l.new_row(r, i);
                m_k1.old_of[static_cast<size_t>(l.new_row(r, i))] = l.old_row(r, from);
            }
            const int last = l.to[3].stride, span = wg::swap_span(l);
            std::vector<int> p0, p1;
            for (int k = 0; k < last; ++k) if (m_k1.old_of[static_cast<size_t>(l.new_row(r, l.own - 1 - k))] < l.from[1].first) p0.push_back(l.own - 1 - k);
            for (int k = 0; k < span; ++k) if (m_k1.old_of[static_cast<size_t>(l.new_row(r, l.own - 1 - last - k))] >= l.from[1].first) p1.push_back(l.own - 1 - last - k);
            for (size_t k = 0; k < std::min(p0.size(), p1.size()); ++k) {
                const int na = l.new_row(r, p0[k]), nb = l.new_row(r, p1[k]);
                std::swap(m_k1.old_of[static_cast<size_t>(na)], m_k1.old_of[static_cast<size_t>(nb)]);
                m_k1.new_of[static_cast<size_t>(m_k1.old_of[static_cast<size_t>(na)])] = na;
                m_k1.new_of[static_cast<size_t>(m_k1.old_of[static_cast<size_t>(nb)])] = nb;
            }
        }
        const auto jc_k1 = ref::judge_quarters(l, c, m_k1);
        const auto got_k12 = make_quarters_bounded(l, c, 0, wg::kMinSavedVisits);
        CHECK(got_k12.accepted && ref::check_map(l, c, got_k12.map, 0).empty());
        // With k2 sorting inside the 16,384-row anchor bucket, subtopic A (group 0) separates from B (group 1)!
        CHECK(got_k12.counts.dv > jc_k1.dv);
        CHECK(got_k12.score > wg::quarters_score(jc_k1.dv, jc_k1.dt, jc_k1.dr));
        verify_zero_ulp_reduction(l, c, got_k12.map, 0);
    }

    // 2. All-equal routes: (k1, k2) ties are completely stable -> dV=0, dT=0, dR=0, score=0 -> identity!
    {
        const std::vector<std::array<int, 6>> rows(32768, {3, 64, 65, 200, 382, 383});
        const auto c = csr_of(rows);
        const auto got = make_quarters_bounded(l, c, 0, wg::kMinSavedVisits);
        CHECK(!got.accepted && got.counts.dv == 0 && got.counts.dt == 0 && got.counts.dr == 0 && got.score == 0);
        CHECK(ref::check_map(l, c, got.map, 0).empty());
        CHECK(got.map.row13 == c.rows && got.map.row2 == c.rows);
        for (int i = 0; i < l.own; ++i) CHECK(got.map.own[static_cast<size_t>(i)] == i);
    }

    // 3. Already perfectly clustered by source part -> dV < 0, score < 0 -> fallback to exact identity!
    {
        std::mt19937 rng(17);
        std::vector<std::array<int, 6>> rows(32768);
        for (int r = 0; r < 32768; ++r) {
            const int g = wg::Layout::range(l.from, l.n_from, r);
            for (int s = 0; s < 6; ++s) {
                do rows[static_cast<size_t>(r)][static_cast<size_t>(s)] = g * 96 + static_cast<int>(rng() % 96u);
                while (std::find(rows[static_cast<size_t>(r)].begin(),
                                 rows[static_cast<size_t>(r)].begin() + s,
                                 rows[static_cast<size_t>(r)][static_cast<size_t>(s)]) !=
                       rows[static_cast<size_t>(r)].begin() + s);
            }
        }
        const auto c = csr_of(rows);
        for (int self = 0; self < 4; ++self) {
            const auto got = make_quarters_bounded(l, c, self, wg::kMinSavedVisits);
            CHECK(!got.accepted && got.counts.dv < 0 && got.score < 0);
            CHECK(ref::check_map(l, c, got.map, self).empty());
            CHECK(got.map.row13 == c.rows && got.map.row2 == c.rows && got.map.rw == c.rw && got.map.slot == c.slot);
            for (int i = 0; i < l.own; ++i) CHECK(got.map.own[static_cast<size_t>(i)] == i);
            verify_zero_ulp_reduction(l, c, got.map, self);
        }
    }

    // 4. Exact threshold boundary (score == min_score rejects, score == min_score + 1 accepts)
    //    AND fail-closed invariant fault (fault != 0 forces identity even when score > 0).
    {
        const auto c = csr_of(gen_topics(32768, 90 + 32768));
        const auto acc = make_quarters_bounded(l, c, 0, wg::kMinSavedVisits);
        CHECK(acc.accepted && acc.score > 0);
        const auto eq_rej = make_quarters_bounded(l, c, 0, wg::kMinSavedVisits, acc.score);
        CHECK(!eq_rej.accepted && eq_rej.map.row13 == c.rows && eq_rej.map.row2 == c.rows);
        const auto minus1_acc = make_quarters_bounded(l, c, 0, wg::kMinSavedVisits, acc.score - 1);
        CHECK(minus1_acc.accepted && minus1_acc.map.new_of == acc.map.new_of);
        const auto faulted = make_quarters_bounded(l, c, 0, wg::kMinSavedVisits, wg::kMinQuarterScore, /*inject_fault=*/true);
        CHECK(!faulted.accepted && faulted.map.row13 == c.rows && faulted.map.row2 == c.rows);
        for (int i = 0; i < l.own; ++i) CHECK(faulted.map.own[static_cast<size_t>(i)] == i);
    }

    // 5. Degenerate 1-expert-per-row CSR (k2 == kNoKey) + empty active expert: zero OOB and exact parity!
    {
        const auto l_small = wg::quarters({4, 4, 4, 4}, 4);
        CHECK(l_small.world == 4 && l_small.rows == 16 && l_small.own == 4);
        ref::HostCsr c;
        c.offs = {0, 4, 4, 16}; // expert 1 is an empty active expert!
        c.eids = {5, 9, 12};
        for (int r = 0; r < 4; ++r) { c.rows.push_back(r * 4 + 3); c.rw.push_back(1.0f); c.slot.push_back(0); }
        for (int r = 0; r < 16; ++r) {
            if (r % 4 == 3) continue;
            c.rows.push_back(r); c.rw.push_back(1.0f); c.slot.push_back(0);
        }
        const auto want = ref::make_quarters(l_small, c, 0, 1, nullptr, nullptr, std::numeric_limits<int64_t>::min());
        const auto got  = make_quarters_bounded(l_small, c, 0, 1, std::numeric_limits<int64_t>::min());
        CHECK(ref::check_map(l_small, c, got.map, 0).empty());
        CHECK(got.map.new_of == want.new_of && got.map.old_of == want.old_of && got.map.own == want.own);
        CHECK(wg::secondary_key(wg::expert_key(4, 5), wg::kNoKey) == wg::expert_key(4, 5));
        CHECK(wg::key_expert_safe(wg::kNoKey) == 0);
    }
}

void test_env_bypass_tables_and_revision() {
    // 1. DS41_PREFILL_W2_GROUP=0 exact bypass (both parse_switch and env_switch).
    CHECK(!wg::parse_switch("0", false));
    CHECK(!wg::parse_switch("0", true));
    CHECK(!wg::parse_switch(nullptr, false)); // TP4 default off
    CHECK(wg::parse_switch(nullptr, true));   // TP2 default on
    CHECK(wg::parse_switch("1", false));
    CHECK(!wg::parse_switch("2", true));
    CHECK(!wg::parse_switch("true", true));
    {
        const char* prev = std::getenv("DS41_PREFILL_W2_GROUP");
        const std::string saved_env = prev ? std::string(prev) : std::string();
        const bool had_env = prev != nullptr;
        CHECK(setenv("DS41_PREFILL_W2_GROUP", "0", 1) == 0);
        CHECK(!wg::env_switch(false) && !wg::env_switch(true));
        CHECK(setenv("DS41_PREFILL_W2_GROUP", "1", 1) == 0);
        CHECK(wg::env_switch(false) && wg::env_switch(true));
        CHECK(unsetenv("DS41_PREFILL_W2_GROUP") == 0);
        CHECK(!wg::env_switch(false) && wg::env_switch(true));
        if (had_env) CHECK(setenv("DS41_PREFILL_W2_GROUP", saved_env.c_str(), 1) == 0);
    }

    // 2. Signed 64-bit fixed-point score properties & overflow safety.
    CHECK(wg::quarters_score(0, 0, 0) == 0);
    CHECK(!wg::quarters_accept(0, 0, 0));
    CHECK(wg::quarters_score(137, 39, 3745) > 0);
    CHECK(wg::quarters_accept(137, 39, 3745));
    CHECK(!wg::quarters_accept(10, 0, 1000)); // small visit gain outweighed by W1/W3 run fragmentation
    CHECK(!wg::quarters_accept(0, 100, 0, wg::kMinSavedVisits)); // fails least_visits floor
    CHECK(wg::quarters_accept(0, 100, 0, 0)); // pure score accepts if least_visits == 0

    // 3. Tables::in layout invariants at 32,768 (extra key2 + tmp + counters < 264 KiB!).
    const size_t bytes32k = wg::Tables::bytes(32768);
    CHECK(bytes32k - 3421700u < 264u * 1024u);
    std::vector<int32_t> mem(bytes32k / 4u + 1u);
    const auto t = wg::Tables::in(mem.data(), 32768);
    CHECK(t.saved == mem.data());
    CHECK(t.delta_tiles == t.saved + 1 && t.delta_runs == t.saved + 2 && t.fault == t.saved + 3);
    CHECK(t.key2 - t.key == 32768 && t.tmp - t.key2 == 32768);
    CHECK(t.row13 - t.bounds == 5 * ds41::kNumRoutedExperts);
    CHECK(t.slot + 32768u * ds41::kTopK <= reinterpret_cast<uint8_t*>(mem.data() + mem.size()));

    // 4. kMapRevision == 3 & agreement_tag() must differ from rev1/rev2 and fold every P3 constant.
    CHECK(wg::kMapRevision == 3 && wg::kKeyPolicy == 2);
    auto hash_tag = [](std::initializer_list<uint64_t> vals) {
        uint64_t h = 14695981039346656037ull;
        for (const uint64_t v : vals) h = (h ^ v) * 1099511628211ull;
        return h;
    };
    const uint64_t rev2_tag = hash_tag({uint64_t(2), uint64_t(wg::kPairGain), uint64_t(wg::kVisitCost),
                                        uint64_t(wg::kFixedCost), uint64_t(300), uint64_t(wg::kMaxTail)});
    const uint64_t rev3_tag = hash_tag({wg::kMapRevision, wg::kKeyPolicy, uint64_t(wg::kPairGain), uint64_t(wg::kVisitCost),
                                        uint64_t(wg::kFixedCost), uint64_t(wg::kMinSavedVisits), uint64_t(wg::kScoreAlpha),
                                        uint64_t(wg::kScoreBeta), uint64_t(wg::kScoreGamma), uint64_t(wg::kMinQuarterScore),
                                        uint64_t(wg::kMaxTail)});
    CHECK(wg::agreement_tag() == rev3_tag);
    CHECK(wg::agreement_tag() != rev2_tag);

    // 5. Reject out-of-bounds layouts & accept exact boundaries.
    CHECK(wg::quarters({9216, 7168, 8704, 6912}, 2).world == 0);
    CHECK(wg::quarters({9216, 7168, 8704, 6912}, 3).world == 0);
    CHECK(wg::quarters({9216, 7168, -4, 6912}, 4).world == 0);
    CHECK(wg::quarters({9216, 7168, 8702, 6912}, 4).world == 0);
    CHECK(wg::quarters({9216, 7168, 8704, 4 * (wg::kMaxTail + 1)}, 4).world == 0);
    CHECK(wg::quarters({4 * (wg::kMaxTail + 1), 7168, 8704, 6912}, 4).world == 0);
    CHECK(wg::quarters({9216, 7168, 4 * (wg::kMaxTail + 1), 6912}, 4).world == 0);
    CHECK(wg::quarters({9216, 4 * 60000, 8704, 6912}, 4).world == 0);
    const auto bnd = wg::quarters({4 * wg::kMaxTail, 4, 4, 4 * wg::kMaxTail}, 4);
    CHECK(bnd.world == 4 && wg::swap_span(bnd) == wg::kMaxTail && bnd.to[3].stride == wg::kMaxTail);
    const auto own_max = wg::quarters({16384, 212992, 16384, 16384}, 4);
    CHECK(own_max.world == 4 && own_max.own == 65536 && own_max.rows == 262144);
    CHECK(wg::quarters({16384, 212996, 16384, 16384}, 4).world == 0);
}

} // namespace

int main() {
    test_geometry_sweep_8192();
    test_uniform_and_128k_unlock();
    test_bounded_equivalence_and_adversarial();
    test_secondary_key_and_fallback_edges();
    test_env_bypass_tables_and_revision();
    std::printf("PASS: test_w2_quarters_host (P3 route-aware post-swap scoring + (k1,k2) radix + 0-ULP parity)\n");
    return 0;
}
