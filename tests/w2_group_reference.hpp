#pragma once
// DS41_PREFILL_W2_GROUP on the host: the map as a plain sort, and what any map must fulfil whoever built it.
#include "ds41_prefill_w2_group.hpp"

#include <algorithm>
#include <numeric>
#include <string>
#include <vector>

namespace w2_group_reference {
namespace wg = ds41::w2_group;

struct HostCsr {
    std::vector<int32_t> offs, eids, rows; // offs has one more entry than eids
    std::vector<float>   rw;
    std::vector<uint8_t> slot;
};
struct HostMap {
    std::vector<int32_t> new_of, old_of, own, bounds, row13, row2;
    std::vector<float>   rw;
    std::vector<uint8_t> slot;
};

inline HostMap sort_rows(const wg::Layout& l, const HostCsr& c, int self) {
    HostMap m;
    const int active = static_cast<int>(c.eids.size());
    std::vector<int32_t> key(static_cast<size_t>(l.places()), wg::kNoKey);
    std::vector<int32_t> key2(static_cast<size_t>(l.places()), wg::kNoKey);
    for (int i = 0; i < active; ++i) {
        const int ek = wg::expert_key(c.offs[size_t(i + 1)] - c.offs[size_t(i)], c.eids[size_t(i)]);
        for (int j = c.offs[size_t(i)]; j < c.offs[size_t(i + 1)]; ++j) {
            const size_t r = size_t(c.rows[size_t(j)]);
            if (ek < key[r]) {
                key2[r] = key[r];
                key[r]  = ek;
            } else if (ek > key[r] && ek < key2[r]) {
                key2[r] = ek;
            }
        }
    }
    m.new_of.assign(key.size(), -1);
    m.old_of.assign(key.size(), -1);
    m.own.assign(size_t(l.own), 0);
    for (int r = 0; r < l.world; ++r) {
        std::vector<int> at(static_cast<size_t>(l.live(r)));
        std::iota(at.begin(), at.end(), 0);
        std::stable_sort(at.begin(), at.end(), [&](int a, int b) {
            const size_t ra = size_t(l.old_row(r, a)), rb = size_t(l.old_row(r, b));
            if (key[ra] != key[rb]) return key[ra] < key[rb];
            return wg::secondary_key(key[ra], key2[ra]) < wg::secondary_key(key[rb], key2[rb]);
        });
        for (int i = 0; i < l.own; ++i) {
            const int from = i < l.live(r) ? at[size_t(i)] : i;
            if (r == self) m.own[size_t(i)] = from;
            if (i >= l.live(r)) continue;
            m.new_of[size_t(l.old_row(r, from))] = l.new_row(r, i);
            m.old_of[size_t(l.new_row(r, i))] = l.old_row(r, from);
        }
    }
    return m;
}
inline void place_pairs(const wg::Layout& l, const HostCsr& c, HostMap& m) {
    const int active = static_cast<int>(c.eids.size());
    m.bounds.assign(size_t(l.n_to + 1) * ds41::kNumRoutedExperts, c.offs.back());
    for (int i = 0; i < active; ++i) {
        for (int g = 0; g < l.n_to; ++g) {
            m.bounds[size_t(g * ds41::kNumRoutedExperts + i)] = static_cast<int32_t>(m.row2.size());
            for (int j = c.offs[size_t(i)]; j < c.offs[size_t(i) + 1]; ++j) {
                const int row = c.rows[size_t(j)], now = m.new_of[size_t(row)];
                if (l.group(now) != g) continue;
                m.row13.push_back(row);
                m.row2.push_back(now);
                m.rw.push_back(c.rw[size_t(j)]);
                m.slot.push_back(c.slot[size_t(j)]);
            }
        }
        m.bounds[size_t(l.n_to * ds41::kNumRoutedExperts + i)] = static_cast<int32_t>(m.row2.size());
    }
}
inline HostMap make_map(const wg::Layout& l, const HostCsr& c, int self) {
    HostMap m = sort_rows(l, c, self);
    place_pairs(l, c, m);
    return m;
}

// Four ranks, wg::quarters(): one exchange after the other from the end of the last two sets, then the verdict.
inline wg::JudgeCounts judge_quarters(const wg::Layout& l, const HostCsr& c, const HostMap& m) {
    wg::JudgeCounts jc{};
    for (size_t i = 0; i < c.eids.size(); ++i) {
        int was_cnt[wg::kMaxGroups]{}, now_cnt[wg::kMaxGroups]{};
        uint32_t sg_mask = 0u;
        for (int j = c.offs[i]; j < c.offs[i + 1]; ++j) {
            const int row = c.rows[size_t(j)];
            const int s   = wg::Layout::range(l.from, l.n_from, row);
            const int g   = l.group(m.new_of[size_t(row)]);
            ++was_cnt[s];
            ++now_cnt[g];
            sg_mask |= 1u << (g * wg::kMaxGroups + s);
        }
        int v_was = 0, v_now = 0, t_was = 0, t_now = 0;
        for (int k = 0; k < wg::kMaxGroups; ++k) {
            v_was += was_cnt[k] > 0;
            v_now += now_cnt[k] > 0;
            t_was += (was_cnt[k] + 127) / 128;
            t_now += (now_cnt[k] + 127) / 128;
        }
        int runs_now = 0;
        for (uint32_t bits = sg_mask; bits != 0u; bits &= bits - 1u) ++runs_now;
        jc.dv += v_was - v_now;
        jc.dt += t_was - t_now;
        jc.dr += runs_now - v_was;
    }
    return jc;
}
inline int saved_visits(const wg::Layout& l, const HostCsr& c, const HostMap& m) {
    return judge_quarters(l, c, m).dv;
}
inline bool first_part_in_last_set(const wg::Layout& l, const HostMap& m) {
    for (int now = l.to[3].first; now < l.rows; ++now) if (m.old_of[size_t(now)] < l.from[1].first) return true;
    return false;
}
inline HostMap make_quarters(const wg::Layout& l, const HostCsr& c, int self, int least,
                             int* saved = nullptr, wg::JudgeCounts* counts = nullptr,
                             int64_t min_score = wg::kMinQuarterScore) {
    HostMap m = sort_rows(l, c, self);
    const auto first = [&](int r, int i) { return m.old_of[size_t(l.new_row(r, i))] < l.from[1].first; };
    for (int r = 0; r < l.world; ++r) {
        const int last = l.own - l.to[3].stride;
        int spare = last - 1;
        for (int i = l.own - 1; i >= last; --i) {
            if (!first(r, i)) continue;
            while (first(r, spare)) --spare;
            int32_t &a = m.old_of[size_t(l.new_row(r, i))], &b = m.old_of[size_t(l.new_row(r, spare))];
            std::swap(a, b);
            m.new_of[size_t(a)] = l.new_row(r, i);
            m.new_of[size_t(b)] = l.new_row(r, spare);
            if (r == self) std::swap(m.own[size_t(i)], m.own[size_t(spare)]);
            --spare;
        }
    }
    const wg::JudgeCounts jc = judge_quarters(l, c, m);
    if (saved) *saved = jc.dv;
    if (counts) *counts = jc;
    if (!wg::quarters_accept(jc.dv, jc.dt, jc.dr, least, min_score)) {
        std::iota(m.new_of.begin(), m.new_of.end(), 0);
        std::iota(m.old_of.begin(), m.old_of.end(), 0);
        std::iota(m.own.begin(), m.own.end(), 0);
    }
    place_pairs(l, c, m);
    return m;
}

// The first thing that is wrong with a map, or an empty string. It does not know the sort key.
inline std::string check_map(const wg::Layout& l, const HostCsr& c, const HostMap& m, int self) {
    const int active = static_cast<int>(c.eids.size());
    std::vector<int> seen(static_cast<size_t>(l.places()), 0);
    for (int r = 0; r < l.world; ++r) {
        for (int i = 0; i < l.own; ++i) {
            const int now = l.new_row(r, i), old = m.old_of[size_t(now)];
            if (i >= l.live(r)) {
                if (old != -1) return "padding has a row";
                if (r == self && m.own[size_t(i)] != i) return "padding moved in the store";
                continue;
            }
            if (old < 0 || old >= l.places()) return "no row at a place";
            int home = 0; // the place of the old row in this rank
            while (home < l.live(r) && l.old_row(r, home) != old) ++home;
            if (home == l.live(r)) return "a row left its rank";
            if (seen[size_t(old)]++) return "a row is there twice";
            if (m.new_of[size_t(old)] != now) return "new_of and old_of differ";
            if (r == self && m.own[size_t(i)] != home) return "the store puts a row elsewhere";
        }
    }
    const auto bound = [&](int g, int i) { return m.bounds[size_t(g * ds41::kNumRoutedExperts + i)]; };
    for (int i = 0; i < active; ++i) {
        if (bound(0, i) != c.offs[size_t(i)] || bound(l.n_to, i) != c.offs[size_t(i) + 1]) return "an expert has other pairs";
        for (int g = 0; g < l.n_to; ++g) {
            if (bound(g + 1, i) < bound(g, i)) return "bounds fall";
            int j = c.offs[size_t(i)]; // the pairs of the group in their old order
            for (int k = bound(g, i); k < bound(g + 1, i); ++k, ++j) {
                if (l.group(m.row2[size_t(k)]) != g) return "a pair is in the wrong group";
                while (j < c.offs[size_t(i) + 1] && l.group(m.new_of[size_t(c.rows[size_t(j)])]) != g) ++j;
                if (j == c.offs[size_t(i) + 1] || c.rows[size_t(j)] != m.row13[size_t(k)]) return "a pair has another row";
                if (m.row2[size_t(k)] != m.new_of[size_t(m.row13[size_t(k)])]) return "a pair goes to another place";
                if (c.rw[size_t(j)] != m.rw[size_t(k)]) return "a pair has another weight";
                if (c.slot[size_t(j)] != m.slot[size_t(k)]) return "a pair has another slot";
            }
        }
    }
    return {};
}

} // namespace w2_group_reference
