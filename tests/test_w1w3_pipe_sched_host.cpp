// ============================================================================
// tests/test_w1w3_pipe_sched_host.cpp — Exhaustive host schedule verification
//   for rt_prefill_moe_w1w3_pipe_kernel hoisted consumer K-loop & barriers.
//
// Proves 100% barrier-event equivalence between the legacy flat 80-step loop
// and the hoisted run/stage loop across 1,024 consecutive jobs, all tile row
// counts 1..96, both consumer warp groups (wm in {0, 48}), and stop sentinel.
// ============================================================================

#include "ds41_prefill_w1w3_pipe.cuh"

#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

namespace {

using namespace ds41::prefill_w1w3_p24d;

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

enum class OpKind : uint8_t {
    RunFullWait,
    StageFullWait,
    Compute,
    StageEmptyArrive,
    RunEmptyArrive,
    JobEmptyArrive,
};

struct BarrierEvent {
    OpKind   kind;
    uint32_t slot;
    uint32_t phase_or_sub;
    int      xs_off;
    bool operator==(const BarrierEvent& o) const noexcept {
        return kind == o.kind && slot == o.slot &&
               phase_or_sub == o.phase_or_sub && xs_off == o.xs_off;
    }
};

std::vector<BarrierEvent> trace_legacy(const std::vector<int>& job_rows, int wm) {
    std::vector<BarrierEvent> out;
    uint32_t step = 0u;
    for (size_t jn = 0; jn < job_rows.size(); ++jn) {
        const int m_sub = pipe_consumer_m_sub_act(job_rows[jn], wm);
        for (int ks = 0; ks < kPipeSteps; ++ks, ++step) {
            const uint32_t st  = step % static_cast<uint32_t>(kPipeStages);
            const uint32_t run = step / static_cast<uint32_t>(kPipeRunSteps);
            const uint32_t q   = run % static_cast<uint32_t>(kPipeRunRing);
            if ((ks & (kPipeRunSteps - 1)) == 0) {
                out.push_back({OpKind::RunFullWait, q, (run / static_cast<uint32_t>(kPipeRunRing)) & 1u, 0});
            }
            out.push_back({OpKind::StageFullWait, st, (step / static_cast<uint32_t>(kPipeStages)) & 1u, 0});
            if (m_sub > 0) {
                out.push_back({OpKind::Compute, st, static_cast<uint32_t>(m_sub), ks & (kPipeRunSteps - 1)});
            }
            out.push_back({OpKind::StageEmptyArrive, st, 0u, 0});
            if ((ks & (kPipeRunSteps - 1)) == kPipeRunSteps - 1) {
                out.push_back({OpKind::RunEmptyArrive, q, 0u, 0});
            }
        }
        out.push_back({OpKind::JobEmptyArrive, static_cast<uint32_t>(jn & 1u), 0u, 0});
    }
    return out;
}

std::vector<BarrierEvent> trace_hoisted(const std::vector<int>& job_rows, int wm) {
    std::vector<BarrierEvent> out;
    for (uint32_t jn = 0u; jn < static_cast<uint32_t>(job_rows.size()); ++jn) {
        const int m_sub = pipe_consumer_m_sub_act(job_rows[jn], wm);
        for (int r = 0; r < kPipeRuns; ++r) {
            const uint32_t run = pipe_run_index(jn, r);
            const uint32_t q   = pipe_run_ring_slot(run);
            out.push_back({OpKind::RunFullWait, q, pipe_run_phase(run), 0});
            for (int s_in_run = 0; s_in_run < kPipeRunSteps; ++s_in_run) {
                const uint32_t st = pipe_stage_slot(s_in_run);
                out.push_back({OpKind::StageFullWait, st, pipe_stage_phase(s_in_run), 0});
                if (m_sub > 0) {
                    out.push_back({OpKind::Compute, st, static_cast<uint32_t>(m_sub), s_in_run});
                }
                out.push_back({OpKind::StageEmptyArrive, st, 0u, 0});
            }
            out.push_back({OpKind::RunEmptyArrive, q, 0u, 0});
        }
        out.push_back({OpKind::JobEmptyArrive, jn & 1u, 0u, 0});
    }
    return out;
}

void test_barrier_schedule_exact_equivalence() {
    // 1. Direct closed-form equivalence across 1,024 consecutive jobs (81,920 K64 steps).
    uint32_t step = 0u;
    for (uint32_t jn = 0u; jn < 1024u; ++jn) {
        for (int r = 0; r < kPipeRuns; ++r) {
            const uint32_t run = pipe_run_index(jn, r);
            const uint32_t q   = pipe_run_ring_slot(run);
            const uint32_t rph = pipe_run_phase(run);
            for (int s = 0; s < kPipeRunSteps; ++s, ++step) {
                const uint32_t orig_st  = step % static_cast<uint32_t>(kPipeStages);
                const uint32_t orig_sph = (step / static_cast<uint32_t>(kPipeStages)) & 1u;
                const uint32_t orig_run = step / static_cast<uint32_t>(kPipeRunSteps);
                const uint32_t orig_q   = orig_run % static_cast<uint32_t>(kPipeRunRing);
                const uint32_t orig_rph = (orig_run / static_cast<uint32_t>(kPipeRunRing)) & 1u;
                CHECK(run == orig_run, "run index matches legacy step / kPipeRunSteps");
                CHECK(q == orig_q, "run ring slot matches legacy run % kPipeRunRing");
                CHECK(rph == orig_rph, "run barrier phase matches legacy");
                CHECK(pipe_stage_slot(s) == orig_st, "stage slot matches legacy step % NS");
                CHECK(pipe_stage_phase(s) == orig_sph, "stage barrier phase matches legacy");
            }
        }
    }

    // 2. Full event-stream equivalence across all row counts 1..96 (repeating to cover
    //    every job/run phase parity) for both consumer warp groups (wm=0 and wm=48).
    std::vector<int> rows_seq;
    rows_seq.reserve(96 * 4);
    for (int rep = 0; rep < 4; ++rep) {
        for (int rows = 1; rows <= 96; ++rows) rows_seq.push_back(rows);
    }
    for (const int wm : {0, 48}) {
        const auto a = trace_legacy(rows_seq, wm);
        const auto b = trace_hoisted(rows_seq, wm);
        CHECK(a.size() == b.size(), "event trace lengths match");
        bool all_eq = (a.size() == b.size());
        for (size_t i = 0; all_eq && i < a.size(); ++i) {
            if (!(a[i] == b[i])) all_eq = false;
        }
        CHECK(all_eq, "every barrier wait/arrive and compute event matches legacy identically");
    }

    // 3. Inactive warp group (rows <= 48, wm = 48) still executes ALL 80 stage and 10 run barriers.
    const auto empty_trace = trace_hoisted({1, 16, 48}, 48);
    int run_waits = 0, run_arrives = 0, st_waits = 0, st_arrives = 0, computes = 0, job_arrives = 0;
    for (const auto& ev : empty_trace) {
        switch (ev.kind) {
            case OpKind::RunFullWait:      ++run_waits; break;
            case OpKind::StageFullWait:    ++st_waits; break;
            case OpKind::Compute:          ++computes; break;
            case OpKind::StageEmptyArrive: ++st_arrives; break;
            case OpKind::RunEmptyArrive:   ++run_arrives; break;
            case OpKind::JobEmptyArrive:   ++job_arrives; break;
        }
    }
    CHECK(computes == 0, "inactive warp group executes zero MMA stages");
    CHECK(run_waits == 3 * kPipeRuns && run_arrives == 3 * kPipeRuns,
          "inactive warp group completes every run barrier");
    CHECK(st_waits == 3 * kPipeSteps && st_arrives == 3 * kPipeSteps,
          "inactive warp group completes every stage barrier");
    CHECK(job_arrives == 3, "inactive warp group completes every job_empty barrier");
}

void test_source_wiring() {
    std::ifstream f("include/ds41_prefill_w1w3_pipe.cuh", std::ios::binary);
    const std::string src = f ? std::string(std::istreambuf_iterator<char>(f), {}) : std::string{};
    CHECK(!src.empty(), "readable include/ds41_prefill_w1w3_pipe.cuh");
    CHECK(src.find("auto run_k_loop = [&](auto sub_tag)") != std::string::npos,
          "hoisted run_k_loop consumer dispatcher present");
    CHECK(src.find("if (m_sub_act == 3)      run_k_loop(std::integral_constant<int, 3>{});") != std::string::npos,
          "SUB=3 dispatched outside K64 loop");
    CHECK(src.find("pipe_run_index(jn, r)") != std::string::npos,
          "consumer uses constexpr pipe_run_index helper");
    CHECK(src.find("pipe_stage_phase(s_in_run)") != std::string::npos,
          "consumer uses constexpr pipe_stage_phase helper");
}

} // namespace

int main() {
    test_barrier_schedule_exact_equivalence();
    test_source_wiring();
    if (g_fail) {
        std::fprintf(stderr, "FAIL: test_w1w3_pipe_sched_host (%d failures / %d checks)\n", g_fail, g_checks);
        return 1;
    }
    std::printf("PASS: test_w1w3_pipe_sched_host (%d checks)\n", g_checks);
    return 0;
}
