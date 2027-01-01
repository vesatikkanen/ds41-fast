// DS41_IDX_SPLIT host checks: the planner finds the cheapest cut whose parts fit the exchange
// (against every contiguous cut), the ranks agree on one cover of the rows, each rank's row
// groups are groups of the full batch, slot IDs 0..127 (DS41_MAX_SLOTS=128) and non-adjacent
// split-slot rejection work cleanly, and StartupAgreement rejects mismatched settings.
#include "ds41_decode_graph.hpp"
#include "ds41_startup_agree.hpp"

#include <algorithm>
#include <cstdio>
#include <random>
#include <set>
#include <string>
#include <utility>
#include <vector>

using namespace ds41::runtime;
namespace {
int failures = 0;
#define CHECK(cond, ...)                                       \
    do {                                                       \
        if (!(cond)) {                                         \
            std::printf("FAIL %s:%d: ", __FILE__, __LINE__);   \
            std::printf(__VA_ARGS__);                          \
            std::printf("\n");                                 \
            ++failures;                                        \
        }                                                      \
    } while (0)

struct Batch {
    std::vector<int> rows, len; // per request: verify rows, history length
    std::vector<int32_t> slots, pos;
    void build() {
        slots.clear();
        pos.clear();
        for (size_t r = 0; r < rows.size(); ++r)
            for (int i = 0; i < rows[r]; ++i) {
                slots.push_back(static_cast<int32_t>(r) * 3 + 1);
                pos.push_back(len[r] - rows[r] + i);
            }
    }
};

// Enumerate contiguous partitions independently of the dynamic program.
int64_t best_cut(const Batch& b, int cap, int world, size_t first = 0) {
    if (first == b.rows.size()) return 0;
    if (!world) return INT64_MAX;
    int64_t cost = 0, best = INT64_MAX;
    int rows = 0;
    for (size_t i = first; i < b.rows.size(); ++i) {
        rows += b.rows[i];
        if (rows > cap) break;
        cost += idx_split_cost(b.len[i], b.rows[i]);
        best = std::min(best, std::max(cost, best_cut(b, cap, world - 1, i + 1)));
    }
    return best;
}

using Groups = std::set<std::pair<int, int>>; // [first, end) rows of each group, batch-relative

Groups groups_of(const LctxQueryGroups* tiles, int n_tiles, int capacity) {
    Groups out;
    for (int t = 0; t < n_tiles; ++t)
        for (int g = 0; g < tiles[t].count; ++g)
            out.insert({t * capacity + tiles[t].first[g], t * capacity + tiles[t].first[g + 1]});
    return out;
}

void check(Batch& b, const char* what) {
    b.build();
    const int M = static_cast<int>(b.slots.size());
    const int longest = *std::max_element(b.len.begin(), b.len.end());
    int64_t total = 0;
    for (size_t i = 0; i < b.rows.size(); ++i) total += idx_split_cost(b.len[i], b.rows[i]);
    for (int w = 1; w <= ds41::kWorldSize; ++w) {
        const auto best = best_cut(b, (M + 1) / 2, w);
        const bool want = w > 1 && M >= 9 && M <= 64 && longest >= 65536 && best != INT64_MAX &&
            4 * best <= 3 * total && total - best >= 5 * 65536;
        int64_t worst = 0;
        int covered = 0;
        const int cap = M % 2 ? 16 : 32;
        LctxQueryGroups full[kLctxMaxTiles], part[kLctxMaxTiles];
        const int tiles = pack_lctx_query_groups(b.slots.data(), M, cap, full, kLctxMaxTiles);
        const Groups all = groups_of(full, tiles, cap);
        Groups joined;
        const auto leader = plan_idx_split(b.slots.data(), b.pos.data(), M, w, 0);
        for (int r = 0; r < w; ++r) {
            const auto p = plan_idx_split(b.slots.data(), b.pos.data(), M, w, r);
            CHECK(p.active == want, "%s M=%d w=%d r=%d active=%d", what, M, w, r, p.active);
            if (!p.active) continue;
            CHECK(p.rank == r && p.world == w && p.total == M, "wrong rank or shape");
            const int a = p.bounds[r], end = p.bounds[r + 1];
            CHECK(a == covered && end >= a && end - a <= p.cap() && end <= M, "bad range");
            CHECK(p.bytes() == size_t((M + 1) / 2) * 516 * 4, "packet size");
            int32_t pos[kDecodeGraphMaxM]{};
            std::copy(b.pos.begin(), b.pos.end(), pos);
            p.stage(pos);
            CHECK(std::equal(pos + p.cuts, pos + p.cuts + w + 1, leader.bounds), "rank cuts differ");
            for (int i = 0; i < M; ++i) {
                CHECK(pos[i] == b.pos[i], "overwrote input position");
                CHECK(pos[p.masked + i] == (a <= i && i < end ? pos[i] : 0), "masked row %d", i);
            }
            int64_t cost = 0;
            int start = 0;
            for (size_t i = 0; i < b.rows.size(); ++i) {
                if (a <= start && start < end) cost += idx_split_cost(b.len[i], b.rows[i]);
                start += b.rows[i];
                CHECK(start <= end || start - b.rows[i] >= end, "cut inside a request");
            }
            worst = std::max(worst, cost);
            covered = end;
            const int n = pack_lctx_query_groups(b.slots.data(), M, cap, part, kLctxMaxTiles, a, end);
            CHECK(n == tiles, "tile count");
            for (const auto& g : groups_of(part, n, cap)) {
                CHECK(g.first >= a && g.second <= end, "group outside cut");
                CHECK(joined.insert(g).second, "duplicate group");
            }
        }
        if (want) CHECK(covered == M && worst == best && joined == all, "incomplete or suboptimal cut");
    }
}
} // namespace

int main() {
    unsetenv("DS41_IDX_SPLIT");
    CHECK(idx_split_enabled(4) && idx_split_enabled(3) && idx_split_enabled(), "default on W in {3, 4}");
    CHECK(!idx_split_enabled(1) && !idx_split_enabled(2), "default off W<=2");
    setenv("DS41_IDX_SPLIT", "0", 1);
    CHECK(!idx_split_enabled(4) && !idx_split_enabled(3), "explicit 0 disables on W in {3, 4}");
    setenv("DS41_IDX_SPLIT", "10", 1);
    CHECK(!idx_split_enabled(4) && !idx_split_enabled(3), "invalid setting");
    setenv("DS41_IDX_SPLIT", "1", 1);
    CHECK(idx_split_enabled(4) && idx_split_enabled(3) && idx_split_enabled(2), "explicit 1 enables");
    unsetenv("DS41_IDX_SPLIT");
    DecodeGraphKey base{}, split{};
    split.longctx_flags = IdxSplit::graph_bit;
    for (auto seg : {kDecodeGraphSegmentFull, kDecodeGraphSegmentB, kDecodeGraphSegmentC})
        CHECK(!(make_decode_graph_segment_key(base, seg, 0) == make_decode_graph_segment_key(split, seg, 0)),
              "split graph aliases regular graph");
    for (Batch b : {Batch{{4,4}, {65536,65536}, {}, {}}, Batch{{5,4}, {65536,65536}, {}, {}},
                    Batch{{4,4,4}, {500000,1024,1024}, {}, {}}, Batch{{6,3}, {90000,90000}, {}, {}},
                    Batch{{16,16,16,16}, {65536,65536,65536,65536}, {}, {}},
                    Batch{{32,33}, {65536,65536}, {}, {}}}) check(b, "boundary");
    // Four requests of four rows: one request per rank fits, although a cheaper-looking
    // cut puts three of them, 12 rows, on one rank (more than the 8 a part may hold).
    std::vector<int> lens = {58000, 97000, 145000, 319000};
    int orders = 0;
    do {
        Batch b{{4, 4, 4, 4}, lens, {}, {}};
        check(b, "four requests of four rows");
        ++orders;
    } while (std::next_permutation(lens.begin(), lens.end()));

    std::mt19937 rng(7);
    int cases = 0;
    for (; cases < 30000; ++cases) {
        Batch b;
        const int n = 2 + static_cast<int>(rng() % 9);
        for (int i = 0; i < n; ++i) {
            b.rows.push_back(1 + static_cast<int>(rng() % 8));
            b.len.push_back(rng() % 4 == 0 ? 1000 + static_cast<int>(rng() % 20000) : 20000 + static_cast<int>(rng() % 320000));
        }
        if (rng() % 5 == 0) std::fill(b.len.begin(), b.len.end(), b.len[0]); // ties
        check(b, "random batch");
    }
    if (failures) {
        std::printf("test_idx_split_host: %d failures\n", failures);
        return 1;
    }

    // Two-rank cut-movement check (M=23, 11+12 vs 12+11 -> bounds[1] moves 11 <-> 12).
    {
        int32_t s23[23]{}, p23[23]{};
        int cuts[2] = {-1, -1};
        for (int layout : {0, 1}) {
            const int split_at = layout ? 12 : 11;
            for (int i = 0; i < 23; ++i) {
                s23[i] = i < split_at ? 100 : 127; // exercise high slot IDs (DS41_MAX_SLOTS=128)
                p23[i] = (i < split_at ? 67000 : 85000) + i;
            }
            const auto p0 = plan_idx_split(s23, p23, 23, 2, 0);
            const auto p1 = plan_idx_split(s23, p23, 23, 2, 1);
            CHECK(p0.active && p1.active, "M=23 TP=2 split must activate");
            CHECK(p0.bounds[1] == split_at && p1.bounds[1] == split_at,
                  "M=23 TP=2 cut expected %d got %d/%d", split_at, p0.bounds[1], p1.bounds[1]);
            cuts[layout] = p0.bounds[1];
        }
        CHECK(cuts[0] != cuts[1], "M=23 TP=2 cut must move across layouts (%d vs %d)", cuts[0], cuts[1]);
    }

    // High slot IDs (64..127 for DS41_MAX_SLOTS=128) and non-adjacent duplicate slot refusal.
    {
        int32_t s_hi[16]{}, p_hi[16]{};
        for (int i = 0; i < 16; ++i) {
            s_hi[i] = 124 + (i / 4); // slots 124, 125, 126, 127
            p_hi[i] = 90000 + i;
        }
        for (int r = 0; r < 4; ++r) {
            const auto p = plan_idx_split(s_hi, p_hi, 16, 4, r);
            CHECK(p.active && p.bounds[r] == r * 4 && p.bounds[r + 1] == (r + 1) * 4,
                  "high slot IDs 124..127 split cleanly on rank %d", r);
        }
        // Non-adjacent rows of slot 124 must be refused so two ranks never duplicate its history search.
        s_hi[12] = 124; s_hi[13] = 124; s_hi[14] = 124; s_hi[15] = 124;
        CHECK(!plan_idx_split(s_hi, p_hi, 16, 4, 0).active,
              "non-adjacent runs of the same slot must be refused");
    }

    // StartupAgreement mismatch rejection: ranks started with different DS41_IDX_SPLIT settings
    // or readiness outcomes must be rejected at cluster startup, while default-off adds 0 bits.
    {
        CHECK(idx_split_startup_flags(false, false) == 0ULL,
              "default-off DS41_IDX_SPLIT adds zero bits to StartupAgreement");
        const uint64_t f_off   = idx_split_startup_flags(false, false);
        const uint64_t f_req   = idx_split_startup_flags(true,  false);
        const uint64_t f_ready = idx_split_startup_flags(true,  true);
        CHECK(f_req != f_off && f_ready != f_off && f_ready != f_req,
              "startup flags distinguish off, requested-not-ready, and ready");

        const auto make_agree = [](uint32_t world, uint64_t flags_bits) {
            ds41::StartupAgreement a{};
            a.abi_version        = 1u;
            a.world_size         = world;
            a.max_slots          = 128u;
            a.max_graph_m        = 64u;
            a.max_model_len      = 1048576u;
            a.kv_pool_tokens     = 20971520u;
            a.flags              = ds41::STARTUP_FLAG_BATCH_INVARIANT | ds41::STARTUP_FLAG_EMBED_REPLICATED;
            a.engram_meta_digest = 1u;
            a.pack_digest_u64    = 2u;
            a.engram_digest_u64  = 3u;
            a.binary_digest_u64  = 0x50465732454E5637ULL ^ flags_bits;
            return a;
        };
        std::string err;
        for (uint32_t w : {2u, 3u, 4u}) {
            ds41::StartupAgreement all_on[4]{};
            for (uint32_t r = 0; r < w; ++r) all_on[r] = make_agree(w, f_ready);
            CHECK(ds41::verify_cluster_agreement(all_on, static_cast<int>(w), &err),
                  "all %u ranks with DS41_IDX_SPLIT=1 ready must agree (%s)", w, err.c_str());

            ds41::StartupAgreement mixed_off[4]{};
            for (uint32_t r = 0; r < w; ++r) mixed_off[r] = make_agree(w, r == 1 ? f_off : f_ready);
            CHECK(!ds41::verify_cluster_agreement(mixed_off, static_cast<int>(w), &err) &&
                      err.find("binary_digest") != std::string::npos,
                  "rank with DS41_IDX_SPLIT=0 vs peers with =1 must be rejected (w=%u)", w);

            ds41::StartupAgreement mixed_ready[4]{};
            for (uint32_t r = 0; r < w; ++r) mixed_ready[r] = make_agree(w, r == 0 ? f_req : f_ready);
            CHECK(!ds41::verify_cluster_agreement(mixed_ready, static_cast<int>(w), &err) &&
                      err.find("binary_digest") != std::string::npos,
                  "rank with DS41_IDX_SPLIT requested-but-not-ready must be rejected (w=%u)", w);
        }
    }

    if (failures) {
        std::printf("test_idx_split_host: %d failures\n", failures);
        return 1;
    }
    std::printf("test_idx_split_host: %d orders, %d random batches, M=23 TP=2 cut move, slots 124..127, split-slot guard, and StartupAgreement OK\n",
                orders, cases);
    return 0;
}
