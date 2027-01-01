#include "ds41_ctrl_fastpath.hpp"
#include "ds41_decode_attn_swa.hpp"
#include "ds41_decode_graph.hpp"
#include "ds41_fork_wire.hpp"
#include "ds41_gumbel_top8_switch.hpp"
#include "ds41_kv_layout.hpp"
#include "ds41_tp_policy.hpp"
#include "ds41_ytree_cont.hpp"

#include <cassert>
#include <cstdio>
#include <limits>
#include <string>

namespace {
using namespace ds41;
using ctrl::WireForkCmd;

static_assert(ctrl::kMaxWireForkBranches == 4 && kv_layout::kMaxForkBranches == 4);
static_assert(c1::TreeBudget::max_forks == 4 && gumbel_top8::kC1TreeMaxForksCap == 4);
static_assert(sizeof(WireForkCmd) == 160 && offsetof(WireForkCmd, cont_tok) == 100);
static_assert(sizeof(p17g::DecodeMetaForkPod) == 64 && offsetof(p17g::DecodeMetaForkPod, j_star) == 28);

void wire(int n) {
    WireForkCmd cmd{};
    cmd.src_slot = 0;
    cmd.base_pos = 126;
    cmd.num_forks = n;
    cmd.winner_idx = n - 1;
    cmd.fork_len[0] = 3;
    cmd.cont_tok[0] = 33;
    cmd.cont_tok[1] = 34;
    int32_t map[5];
    p17g::init_slot_swa_src(map, 5);
    for (int f = 0; f < n; ++f) {
        assert(cmd.fork_slot[f] == -1 && cmd.fork_len[f] == (f ? 1 : 3));
        cmd.fork_slot[f] = f + 1;
        cmd.alt_tok[f] = 20 + f;
        cmd.j_star[f] = f / 2;
        cmd.sib_batch_row[f] = f ? 5 + f : 3;
    }
    p17g::apply_fork_slot_swa_src(map, 5, 0, n, cmd.fork_slot);
    for (int f = 1; f <= 4; ++f) assert(map[f] == (f <= n ? 0 : f));
    p17g::clear_fork_slot_swa_src(map, 5, n, cmd.fork_slot);
    for (int f = 1; f <= 4; ++f) assert(map[f] == f);

    using Trailer = ctrl::CoalescedTruncateState<int32_t, WireForkCmd>;
    Trailer t;
    int32_t item = 987;
    assert(t.stage(&item, 1, &cmd));
    uint8_t bytes[168]{};
    assert(t.inline_payload_bytes() == sizeof(bytes));
    assert(t.write_inline_trailer(bytes) == sizeof(bytes));
    for (size_t size : {sizeof(bytes)-1, sizeof(bytes)}) {
        ctrl::SliceByteReader reader(bytes, size);
        WireForkCmd got{};
        bool has = false;
        std::vector<int32_t> items;
        const bool ok = Trailer::read_inline_trailer(reader, items, has, got, 1);
        assert(ok == (size == sizeof(bytes)));
        if (ok) {
            assert(has && !reader.remaining() && items.size() == 1 && items[0] == item);
            assert(std::memcmp(&cmd, &got, sizeof(cmd)) == 0);
        }
    }
    // Regression: reject unknown trailer flag bits fail-closed.
    {
        uint8_t bad_bytes[168];
        std::memcpy(bad_bytes, bytes, sizeof(bad_bytes));
        bad_bytes[2] |= 0x02u; // InlineTruncateWireHdr::flags high bit
        ctrl::SliceByteReader bad_reader(bad_bytes, sizeof(bad_bytes));
        WireForkCmd got{};
        bool has = false;
        std::vector<int32_t> items;
        assert(!Trailer::read_inline_trailer(bad_reader, items, has, got, 1));
    }
}

void planning() {
    using namespace gumbel_top8;
    unsetenv("DS41_C1_TREE_MAX_FORKS");
    assert(env_c1_tree_max_forks() == 2 && env_c1_tree_max_forks(false) == 2);
    assert(env_c1_tree_max_forks(true, kC1TreeMaxForksCap, 3) == 2 &&
           env_c1_tree_max_forks(true, kC1TreeMaxForksCap, 2) == 1 &&
           env_c1_tree_max_forks(true, kC1TreeMaxForksCap, 1) == 1);
    setenv("DS41_C1_TREE_GLOBAL_TPS", "100", 1);
    setenv("DS41_YTREE_FORK_ROW_MS", "1.20", 1);
    setenv("DS41_YTREE_FORK_CONT_OVERHEAD_MS", ".08", 1);
    C1BayesRenewalTreeController ctrl;
    ctrl.configure_priors(23.5f, 2.f, .84f);
    assert(ctrl.hurdle.cost_us == 1000000);
    const double p[]{.5, .4, 0.}, q[]{.3, .31, 0.}, r[]{.2, .29, 0.}, pc[]{1., 1.};
    const auto price = c1_dink::ProseCost::prices(1200);
    for (int n = 1; n <= 4; ++n) {
        setenv("DS41_C1_TREE_MAX_FORKS", std::to_string(n).c_str(), 1);
        assert(env_c1_tree_max_forks() == n && env_c1_tree_max_forks(true, 2) == std::min(n, 2));
        assert(ctrl.plan_ytree(2, p, q, r, 0, 1, pc, nullptr, n, 8, 2, .84f, 1.2f).F == n);
        for (int global = 0; global <= 1; ++global) {
            ctrl.hurdle = global ? ytree_p28a::global_rate() : top16_bayes::RenewalRate{};
            auto plain = ctrl.plan(2, p, q, r, nullptr, n, 8, 2, .84f, &price);
            auto y = ctrl.plan_ytree(2, p, q, r, 0, 1, pc, nullptr, n, 8, 2, .84f, 1.2f, &price, true);
            assert(plain.F == n && y.F == n && y.K == 2 && y.total_m == 4+n && y.fork_len[0] == 2);
            for (int f = 0; f < n; ++f) {
                assert(plain.fork_depth[f] == f/2 && plain.fork_rank[f] == 1+f%2);
                assert(y.fork_depth[f] == f/2 && y.fork_rank[f] == 1+f%2);
                assert(y.fork_len[f] == (f ? 1 : 2));
            }
        }
    }
    ctrl.hurdle = top16_bayes::RenewalRate::from(200.f, 1000000);
    assert(ctrl.plan(2, p, q, r, nullptr, 4, 8, 2, .84f, &price).F == 2);
    unsetenv("DS41_DSPARK_INGRAPH_YCONT");
    unsetenv("DS41_YTREE_FORK_CONT");
    unsetenv("DS41_YTREE_FORK_MAX_LEN");
    const auto on = parse_top8_switch_config_env();
    setenv("DS41_DSPARK_INGRAPH_YCONT", "0", 1);
    const auto off = parse_top8_switch_config_env();
    assert(!off.ingraph_ycont && on.ingraph_ycont == 2);
    setenv("DS41_DSPARK_INGRAPH_YCONT", "1", 1);
    setenv("DS41_YTREE_FORK_MAX_LEN", "2", 1);
    assert(parse_top8_switch_config_env().ingraph_ycont == 1);
    setenv("DS41_DSPARK_INGRAPH_YCONT", "0", 1);
    assert(parse_top8_switch_config_env().ingraph_ycont == 0);
    assert(top8_switch_config_digest_u64(on) != top8_switch_config_digest_u64(off));
    GraphYContinuation cache{};
    cache.root = 12;
    cache.count = 2;
    cache.rows[0].primary_id = 17;
    cache.rows[0].p_top1 = .82f;
    cache.rows[0].conf = .88f;
    cache.rows[1].primary_id = 23;
    cache.rows[1].p_top1 = .75f;
    cache.rows[1].conf = .79f;
    int32_t tokens[2]{};
    double probs[2]{};
    float confs[2]{};
    assert(!cache.get(1, 12, 1, tokens, probs) && !cache.get(0, 13, 1, tokens, probs));
    assert(!cache.get(0, 12, 3, tokens, probs) && cache.get(0, 12, 2, tokens, probs, confs));
    assert(tokens[0] == 17 && tokens[1] == 23 && probs[1] == .75 &&
           confs[0] == .88f && confs[1] == .79f);

    // Sampled B=1 (finite T > 0) always enables in-graph Y-tree paired continuation.
    // Greedy B=1 (T == 0) enables it only on W <= 2 (tp_feature_policy(W).greedy_ingraph_ycont),
    // keeping W=3/W=4 on the exact baseline greedy path; negative/non-finite T always suppresses it.
    assert(tp::tp_feature_policy(1).greedy_ingraph_ycont);
    assert(tp::tp_feature_policy(2).greedy_ingraph_ycont);
    assert(!tp::tp_feature_policy(3).greedy_ingraph_ycont);
    assert(!tp::tp_feature_policy(4).greedy_ingraph_ycont);
    assert(ytree_p28a::ingraph_ycont_needed_for_temp(0.0f, true));
    assert(ytree_p28a::ingraph_ycont_needed_for_temp(-0.0f, true));
    assert(!ytree_p28a::ingraph_ycont_needed_for_temp(0.0f, false));
    assert(!ytree_p28a::ingraph_ycont_needed_for_temp(-0.0f, false));
    assert(!ytree_p28a::ingraph_ycont_needed_for_temp(-1.0f, true));
    assert(!ytree_p28a::ingraph_ycont_needed_for_temp(-1.0f, false));
    assert(!ytree_p28a::ingraph_ycont_needed_for_temp(std::numeric_limits<float>::quiet_NaN(), true));
    assert(!ytree_p28a::ingraph_ycont_needed_for_temp(std::numeric_limits<float>::infinity(), true));
    assert(!ytree_p28a::ingraph_ycont_needed_for_temp(-std::numeric_limits<float>::infinity(), true));
    assert(ytree_p28a::ingraph_ycont_needed_for_temp(1e-6f, false));
    assert(ytree_p28a::ingraph_ycont_needed_for_temp(0.6f, false));
    assert(ytree_p28a::ingraph_ycont_needed_for_temp(1.0f, false));
    assert(ytree_p28a::ingraph_ycont_needed_for_temp(2.0f, true));

    for (uint8_t base_mode : {uint8_t{1u}, uint8_t{2u}}) {
        runtime::DsparkFullGraphKey greedy_key{};
        greedy_key.B = 1;
        greedy_key.K = 5;
        greedy_key.blk = 5;
        greedy_key.use_gumbel_top8 = 1u;
        greedy_key.p17f_fast = base_mode;
        runtime::DsparkFullGraphKey sampled_key = greedy_key;
        sampled_key.p17f_fast = static_cast<uint8_t>(base_mode | 4u);
        assert(!(greedy_key == sampled_key));
        assert(runtime::DsparkFullGraphKeyHash{}(greedy_key) != runtime::DsparkFullGraphKeyHash{}(sampled_key));
    }
}
} // namespace

int main() {
    for (int n = 1; n <= 4; ++n) wire(n);
    planning();
    std::puts("PASS: test_f4_ytree_host (F=1..4 wire, trailer, planning, ingraph ycont)");
}
