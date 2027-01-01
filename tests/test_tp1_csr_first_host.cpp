// ============================================================================
// tests/test_tp1_csr_first_host.cpp — Host tests for TP1 streaming prefill
//   CSR-before-shared scheduling (`tp_policy_.csr_before_shared` +
//   `should_read_csr_before_shared`).
//
// Verifies:
//   1. Policy isolation: `csr_before_shared` is true ONLY for W == 1.
//   2. Exhaustive 2^12 truth table of `should_read_csr_before_shared`.
//   3. Control-flow & error-cleanup ordering across all combinations of
//      (late_shared, shared_beside, one_w2, w2_in_waves, tp1_lm_frame,
//       share_part, use_eid_wave, csr_fail, shared_fail, aux_sync_fail).
//   4. Source wiring pins in `src/runtime/26_moe.cuh`.
// ============================================================================

#include "ds41_tp2_prefill_wave_lm.cuh"
#include "ds41_tp_policy.hpp"

#include <cstdio>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

namespace {

int g_fail = 0;
int g_checks = 0;

#define CHECK(cond, msg)                                                                  \
    do {                                                                                  \
        ++g_checks;                                                                       \
        if (!(cond)) {                                                                    \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, (msg));          \
            ++g_fail;                                                                     \
        }                                                                                 \
    } while (0)

void test_tp_policy_isolation() {
    CHECK( ds41::tp::tp_feature_policy(1).csr_before_shared, "W=1 enables csr_before_shared");
    CHECK(!ds41::tp::tp_feature_policy(2).csr_before_shared, "W=2 disables csr_before_shared");
    CHECK(!ds41::tp::tp_feature_policy(3).csr_before_shared, "W=3 disables csr_before_shared");
    CHECK(!ds41::tp::tp_feature_policy(4).csr_before_shared, "W=4 disables csr_before_shared");
}

void test_exhaustive_gate_truth_table() {
    int enabled_count = 0;
    for (unsigned mask = 0u; mask < (1u << 12); ++mask) {
        ds41::tp2_wave_lm::LateSharedCsrInput in{};
        in.policy_csr_before_shared = (mask & (1u << 0)) != 0u;
        in.forward_is_prefill       = (mask & (1u << 1)) != 0u;
        in.sp_active                = (mask & (1u << 2)) != 0u;
        in.one_w2                   = (mask & (1u << 3)) != 0u;
        in.run_shared               = (mask & (1u << 4)) != 0u;
        in.tp1_lm_frame             = (mask & (1u << 5)) != 0u;
        in.share_part               = (mask & (1u << 6)) != 0u;
        in.mhc_side_decode_scope    = (mask & (1u << 7)) != 0u;
        in.op_prof_active           = (mask & (1u << 8)) != 0u;
        in.binv_exact               = (mask & (1u << 9)) != 0u;
        in.use_eid_wave             = (mask & (1u << 10)) != 0u;
        in.stream_ready             = (mask & (1u << 11)) != 0u;

        const bool want =
            in.policy_csr_before_shared && in.forward_is_prefill && !in.sp_active &&
            !in.one_w2 && in.run_shared && !in.tp1_lm_frame && !in.share_part &&
            !in.mhc_side_decode_scope && !in.op_prof_active && in.binv_exact &&
            in.use_eid_wave && in.stream_ready;
        const bool got = ds41::tp2_wave_lm::should_read_csr_before_shared(in);
        CHECK(got == want, "truth table exact match");
        if (got) ++enabled_count;
    }
    CHECK(enabled_count == 1, "exactly one combination enables late_shared");
}

enum class StepOp : uint8_t {
    FinishShared,
    LmKeep,
    ShareWait,
    ReadCsr,
    SyncAux,
    Quarantine,
    DrainPrestream,
    WaveSweep,
    Fallback,
};

struct SimResult {
    bool ok = false;
    std::vector<StepOp> ops;
};

SimResult run_sim(
    bool late_shared,
    bool shared_beside,
    bool one_w2,
    bool w2_in_waves,
    bool tp1_lm_frame,
    bool share_part,
    bool use_eid_wave,
    bool csr_fail,
    bool shared_fail,
    bool aux_sync_fail
) {
    SimResult res{};
    auto finish_shared = [&]() -> bool {
        res.ops.push_back(StepOp::FinishShared);
        return !shared_fail;
    };

    if (!one_w2 && !late_shared && !finish_shared()) return res;
    if (tp1_lm_frame) {
        res.ops.push_back(StepOp::LmKeep);
        res.ok = true;
        return res;
    }
    if (share_part) {
        res.ops.push_back(StepOp::ShareWait);
        res.ok = true;
        return res;
    }
    if (use_eid_wave) {
        res.ops.push_back(StepOp::ReadCsr);
        if (csr_fail) {
            if (late_shared && shared_beside) {
                res.ops.push_back(StepOp::SyncAux);
                if (aux_sync_fail) res.ops.push_back(StepOp::Quarantine);
            }
            res.ops.push_back(StepOp::DrainPrestream);
            return res;
        }
        if (late_shared && !finish_shared()) {
            if (shared_beside) {
                res.ops.push_back(StepOp::SyncAux);
                if (aux_sync_fail) res.ops.push_back(StepOp::Quarantine);
            }
            res.ops.push_back(StepOp::DrainPrestream);
            return res;
        }
        if (w2_in_waves && !finish_shared()) return res;
        res.ops.push_back(StepOp::WaveSweep);
        res.ok = true;
        return res;
    }
    res.ops.push_back(StepOp::Fallback);
    res.ok = true;
    return res;
}

void test_schedule_and_error_invariants() {
    auto count_op = [](const std::vector<StepOp>& ops, StepOp target) {
        int c = 0;
        for (const auto op : ops) if (op == target) ++c;
        return c;
    };
    auto first_idx = [](const std::vector<StepOp>& ops, StepOp target) {
        for (size_t i = 0; i < ops.size(); ++i) if (ops[i] == target) return static_cast<int>(i);
        return -1;
    };

    for (int world : {1, 2, 3, 4}) {
        const bool pol = ds41::tp::tp_feature_policy(world).csr_before_shared;
        for (int s_beside = 0; s_beside <= 1; ++s_beside)
        for (int one_w2 = 0; one_w2 <= 1; ++one_w2)
        for (int w2_waves_flag = 0; w2_waves_flag <= 1; ++w2_waves_flag)
        for (int lm = 0; lm <= 1; ++lm)
        for (int sp = 0; sp <= 1; ++sp)
        for (int eid = 0; eid <= 1; ++eid)
        for (int csr_fail = 0; csr_fail <= 1; ++csr_fail)
        for (int sh_fail = 0; sh_fail <= 1; ++sh_fail)
        for (int aux_fail = 0; aux_fail <= 1; ++aux_fail) {
            const bool w2_in_waves = (one_w2 != 0) && (w2_waves_flag != 0);
            const bool late_shared = ds41::tp2_wave_lm::should_read_csr_before_shared({
                pol, true, false, one_w2 != 0, true, lm != 0, sp != 0,
                false, false, true, eid != 0, true
            });
            const auto r = run_sim(late_shared, s_beside != 0, one_w2 != 0, w2_in_waves,
                                   lm != 0, sp != 0, eid != 0, csr_fail != 0, sh_fail != 0, aux_fail != 0);
            const auto legacy = run_sim(false, s_beside != 0, one_w2 != 0, w2_in_waves,
                                        lm != 0, sp != 0, eid != 0, csr_fail != 0, sh_fail != 0, aux_fail != 0);

            if (!late_shared) {
                CHECK(r.ok == legacy.ok && r.ops == legacy.ops,
                      "non-qualifying paths preserve 100% legacy control flow");
                continue;
            }
            // Qualifying TP1 streaming prefill path (world == 1, !one_w2, !lm, !sp, eid).
            CHECK(world == 1, "late_shared only triggers on W=1");
            const int i_csr = first_idx(r.ops, StepOp::ReadCsr);
            const int i_sh  = first_idx(r.ops, StepOp::FinishShared);
            const int i_wv  = first_idx(r.ops, StepOp::WaveSweep);
            CHECK(i_csr == 0, "CSR read runs first on late_shared path");
            if (!csr_fail && !sh_fail) {
                CHECK(r.ok, "succeeds when CSR and shared succeed");
                CHECK(count_op(r.ops, StepOp::FinishShared) == 1, "finish_shared called exactly once");
                CHECK(i_csr < i_sh && i_sh < i_wv, "ordering: ReadCsr -> FinishShared -> WaveSweep");
            } else if (csr_fail) {
                CHECK(!r.ok, "fails closed on CSR error");
                CHECK(count_op(r.ops, StepOp::FinishShared) == 0, "finish_shared skipped after CSR error");
                CHECK(count_op(r.ops, StepOp::DrainPrestream) == 1, "prestream drained on CSR error");
                CHECK(count_op(r.ops, StepOp::SyncAux) == (s_beside ? 1 : 0),
                      "s_aux_ synchronized iff shared_beside on CSR error");
                CHECK(count_op(r.ops, StepOp::Quarantine) == (s_beside && aux_fail ? 1 : 0),
                      "quarantined iff s_aux_ sync fails on CSR error");
            } else {
                CHECK(!r.ok, "fails closed on shared error");
                CHECK(count_op(r.ops, StepOp::FinishShared) == 1, "finish_shared attempted once");
                CHECK(count_op(r.ops, StepOp::WaveSweep) == 0, "wave sweep skipped after shared error");
                CHECK(count_op(r.ops, StepOp::DrainPrestream) == 1, "prestream drained on shared error");
                CHECK(count_op(r.ops, StepOp::SyncAux) == (s_beside ? 1 : 0),
                      "s_aux_ synchronized iff shared_beside on shared error");
                CHECK(count_op(r.ops, StepOp::Quarantine) == (s_beside && aux_fail ? 1 : 0),
                      "quarantined iff s_aux_ sync fails on shared error");
            }
        }
    }
}

void test_source_wiring() {
    std::ifstream f("src/runtime/26_moe.cuh", std::ios::binary);
    const std::string src = f ? std::string(std::istreambuf_iterator<char>(f), {}) : std::string{};
    CHECK(!src.empty(), "readable src/runtime/26_moe.cuh");
    CHECK(src.find("ds41::tp2_wave_lm::should_read_csr_before_shared") != std::string::npos,
          "26_moe.cuh calls should_read_csr_before_shared");
    CHECK(src.find("tp_policy_.csr_before_shared") != std::string::npos,
          "26_moe.cuh gates via tp_policy_.csr_before_shared");

    const size_t pos_early_sh = src.find("if (!one_w2 && !late_shared && !finish_shared()) return false;");
    const size_t pos_csr      = src.find("!tp2_read_chunk_csr(d_num_active, chunk, err_out)");
    const size_t pos_late_sh  = src.find("if (late_shared && !finish_shared())");
    const size_t pos_sweep    = src.find("!run_tp2_prefill_wave_sweep(");
    CHECK(pos_early_sh != std::string::npos, "early finish_shared gated by !late_shared");
    CHECK(pos_csr != std::string::npos, "tp2_read_chunk_csr present");
    CHECK(pos_late_sh != std::string::npos, "late finish_shared present");
    CHECK(pos_sweep != std::string::npos, "run_tp2_prefill_wave_sweep present");
    CHECK(pos_early_sh < pos_csr && pos_csr < pos_late_sh && pos_late_sh < pos_sweep,
          "strict order: early_gate -> tp2_read_chunk_csr -> late_finish_shared -> run_tp2_prefill_wave_sweep");

    if (pos_csr != std::string::npos && pos_late_sh != std::string::npos && pos_sweep != std::string::npos &&
        pos_csr < pos_late_sh && pos_late_sh < pos_sweep) {
        const std::string csr_err_block = src.substr(pos_csr, pos_late_sh - pos_csr);
        const std::string sh_err_block  = src.substr(pos_late_sh, pos_sweep - pos_late_sh);
        CHECK(csr_err_block.find("cudaStreamSynchronize(s_aux_)") != std::string::npos,
              "CSR error branch synchronizes s_aux_");
        CHECK(csr_err_block.find("mark_teardown_quarantined()") != std::string::npos,
              "CSR error branch quarantines on s_aux_ sync failure");
        CHECK(csr_err_block.find("drain_tp2_pf_prestream()") != std::string::npos,
              "CSR error branch drains prestream");
        CHECK(sh_err_block.find("cudaStreamSynchronize(s_aux_)") != std::string::npos,
              "late finish_shared error branch synchronizes s_aux_");
        CHECK(sh_err_block.find("mark_teardown_quarantined()") != std::string::npos,
              "late finish_shared error branch quarantines on s_aux_ sync failure");
        CHECK(sh_err_block.find("drain_tp2_pf_prestream()") != std::string::npos,
              "late finish_shared error branch drains prestream");
    }
}

} // namespace

int main() {
    test_tp_policy_isolation();
    test_exhaustive_gate_truth_table();
    test_schedule_and_error_invariants();
    test_source_wiring();
    if (g_fail) {
        std::fprintf(stderr, "FAIL: test_tp1_csr_first_host (%d failures / %d checks)\n", g_fail, g_checks);
        return 1;
    }
    std::printf("PASS: test_tp1_csr_first_host (%d checks)\n", g_checks);
    return 0;
}
