// tests/test_staged_swa_long_copy_host.cpp — Exhaustive host verification for:
//   1. Per-pass staged SWA-128 transaction (0-ULP bit-exact for all n=1..192, e=0..n,
//      confirming naive in-place rollback fails 10,208/18,720 cases starting at (129, 1))
//   2. Per-pass staged 2:1 odd-token carry rollback across all n=1..192, e=0..n, both parities
//   3. Consecutive multi-step accept + reject + wrap-around + slot-reset stress test
//   4. PromptLookup::find_span() & propose_long() across 65,536-ring wrap-around
//   5. DS41_EDIT_COPY_LONG config, high-M cost model, canonical bucket snap, and >32-token drafts
//   6. Multi-slot front-of-step copy bypass planner (all-copy, mixed, C=64, fairness)
//   7. Fail-closed staged-pass validation

#include "ds41_c1_tree_cost_v2.hpp"
#include "ds41_decode_graph.hpp"
#include "ds41_edit_copy.hpp"
#include "ds41_prompt_lookup.hpp"
#include "ds41_staged_swa.hpp"
#include "edit_copy_toy.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

int g_fail = 0;

#define CHECK(cond, ...)                                                               \
    do {                                                                               \
        if (!(cond)) {                                                                 \
            if (++g_fail <= 30) {                                                      \
                std::fprintf(stderr, "FAIL %s:%d (%s): ", __FILE__, __LINE__, #cond);  \
                std::fprintf(stderr, __VA_ARGS__);                                     \
                std::fprintf(stderr, "\n");                                            \
            }                                                                          \
        }                                                                              \
    } while (0)

using ds41::kSwaWindow;
using ds41::staged_swa::StagedCarrySource;
using ds41::staged_swa::StagedSlotSpan;

// Exact deterministic value tag for position `pos` so every token is uniquely identifiable.
constexpr int32_t ring_val(int slot, int pos, int gen) noexcept {
    return (gen << 20) ^ (slot << 14) ^ (pos + 1);
}

// 1. Exhaustive 18,720-case proof at base_pos=0 plus rotated base_pos boundaries.
void test_exhaustive_staged_swa_proof() {
    // Part A: At base_pos = 0, verify exact naive-failure count (10,208 / 18,720, first at (129, 1))
    // AND exact staged-SWA 100% pass (18,720 / 18,720, 0 mismatches).
    int total_cases = 0;
    int naive_corrupt = 0;
    int first_naive_n = -1, first_naive_e = -1;
    int staged_mismatches = 0;

    std::array<int32_t, kSwaWindow> init_ring{};
    for (int i = 0; i < kSwaWindow; ++i) init_ring[static_cast<size_t>(i)] = -(i + 1000);

    for (int n = 1; n <= ds41::staged_swa::kMaxStagedRows; ++n) {
        for (int e = 0; e <= n; ++e) {
            ++total_cases;
            // Golden sequential reference: writes only j = 0 .. e-1.
            std::array<int32_t, kSwaWindow> ref = init_ring;
            for (int j = 0; j < e; ++j) {
                ref[static_cast<size_t>(j & (kSwaWindow - 1))] = 1000 + j;
            }

            // Naive in-place rollback: writes j = 0..n-1 directly to ring (last writer wins),
            // then restores cells for rejected j = e..n-1 from pre-pass snapshot.
            std::array<int32_t, kSwaWindow> naive = init_ring;
            for (int j = 0; j < n; ++j) {
                naive[static_cast<size_t>(j & (kSwaWindow - 1))] = 1000 + j;
            }
            for (int j = e; j < n; ++j) {
                const int cell = j & (kSwaWindow - 1);
                naive[static_cast<size_t>(cell)] = init_ring[static_cast<size_t>(cell)];
            }
            if (naive != ref) {
                ++naive_corrupt;
                if (first_naive_n < 0) {
                    first_naive_n = n;
                    first_naive_e = e;
                }
            }

            // Per-pass staged SWA transaction: forward writes ONLY to staged_buf[0..n-1],
            // live ring stays untouched, then commit scatters j in [first_j, first_j + keep_cnt).
            std::array<int32_t, kSwaWindow> staged = init_ring;
            std::array<int32_t, ds41::staged_swa::kMaxStagedRows> stage_buf{};
            for (int j = 0; j < n; ++j) stage_buf[static_cast<size_t>(j)] = 1000 + j;

            int first_j = 0, keep_cnt = 0;
            const bool ok = ds41::staged_swa::compute_staged_swa_commit_range(
                /*base_pos=*/0, /*batch_start_row=*/0, /*row_count=*/n,
                /*new_len=*/e, first_j, keep_cnt);
            CHECK(ok, "compute_staged_swa_commit_range failed at n=%d e=%d", n, e);
            CHECK(keep_cnt <= kSwaWindow, "keep_cnt=%d exceeds SWA window", keep_cnt);

            // Verify every scatter target ring cell is strictly unique (0 write races).
            std::array<uint8_t, kSwaWindow> written{};
            for (int t = 0; t < keep_cnt; ++t) {
                const int j = first_j + t;
                const int cell = j & (kSwaWindow - 1);
                CHECK(written[static_cast<size_t>(cell)] == 0u,
                      "duplicate writer on ring cell %d at n=%d e=%d", cell, n, e);
                written[static_cast<size_t>(cell)] = 1u;
                staged[static_cast<size_t>(cell)] = stage_buf[static_cast<size_t>(j)];
            }
            if (staged != ref) ++staged_mismatches;
        }
    }

    CHECK(total_cases == 18720, "expected 18720 cases, got %d", total_cases);
    CHECK(naive_corrupt == 10208, "expected 10208 naive corruptions, got %d", naive_corrupt);
    CHECK(first_naive_n == 129 && first_naive_e == 1,
          "expected first naive corruption at (129, 1), got (%d, %d)", first_naive_n, first_naive_e);
    CHECK(staged_mismatches == 0, "staged SWA had %d mismatches at base_pos=0", staged_mismatches);

    // Part B: Exhaustive rotated base_pos boundaries (including wrap boundaries and non-zero batch_start_row).
    const int base_positions[] = {1, 63, 64, 127, 128, 255, 1000};
    int rotated_cases = 0;
    for (int bp : base_positions) {
        for (int n = 1; n <= ds41::staged_swa::kMaxStagedRows; ++n) {
            const int bstart = ds41::staged_swa::kMaxStagedRows - n; // exercise max non-zero batch_start_row
            for (int e = 0; e <= n; ++e) {
                ++rotated_cases;
                std::array<int32_t, kSwaWindow> ref = init_ring;
                for (int j = 0; j < e; ++j) {
                    ref[static_cast<size_t>((bp + j) & (kSwaWindow - 1))] = bp + j + 50000;
                }
                std::array<int32_t, ds41::staged_swa::kMaxStagedRows> stage_buf{};
                stage_buf.fill(-999999);
                for (int j = 0; j < n; ++j) {
                    stage_buf[static_cast<size_t>(bstart + j)] = bp + j + 50000;
                }
                std::array<int32_t, kSwaWindow> staged = init_ring;
                int first_j = 0, keep_cnt = 0;
                CHECK(ds41::staged_swa::compute_staged_swa_commit_range(
                          bp, bstart, n, bp + e, first_j, keep_cnt),
                      "range fail bp=%d n=%d e=%d", bp, n, e);
                for (int t = 0; t < keep_cnt; ++t) {
                    const int j = first_j + t;
                    staged[static_cast<size_t>((bp + j) & (kSwaWindow - 1))] =
                        stage_buf[static_cast<size_t>(bstart + j)];
                }
                CHECK(staged == ref, "staged mismatch bp=%d bstart=%d n=%d e=%d", bp, bstart, n, e);
            }
        }
    }
    std::printf("[PASS] exhaustive SWA staged proof: %d base0 + %d rotated = %d cases, "
                "0 mismatches (naive in-place corrupted %d/%d, first at n=%d e=%d)\n",
                total_cases, rotated_cases, total_cases + rotated_cases,
                naive_corrupt, total_cases, first_naive_n, first_naive_e);
}

// 2. Exhaustive 2:1 odd-token carry rollback proof for both even & odd base_pos across n=1..192, e=0..n.
void test_exhaustive_staged_carry_proof() {
    int total_cases = 0;
    const int base_positions[] = {0, 1, 100, 101, 255, 256};
    for (int bp : base_positions) {
        const int pre_carry_pos = ((bp & 1) == 1) ? (bp - 1) : -1;
        const int32_t pre_carry_val = (pre_carry_pos >= 0) ? (10000 + pre_carry_pos) : -1;
        for (int n = 1; n <= ds41::staged_swa::kMaxStagedRows; ++n) {
            const int bstart = (bp * 7) % (ds41::staged_swa::kMaxStagedRows - n + 1);
            // Simulate forward pass carry evolution & global-row staged even recording.
            int live_carry_pos = pre_carry_pos;
            int32_t live_carry_val = pre_carry_val;
            std::array<int32_t, ds41::staged_swa::kMaxStagedRows> staged_even_pos{};
            std::array<int32_t, ds41::staged_swa::kMaxStagedRows> staged_even_val{};
            staged_even_pos.fill(-1);
            staged_even_val.fill(-1);

            for (int j = 0; j < n; ++j) {
                const int pos = bp + j;
                const int m = bstart + j;
                if ((pos & 1) == 0) {
                    staged_even_pos[static_cast<size_t>(m)] = pos;
                    staged_even_val[static_cast<size_t>(m)] = 10000 + pos;
                    live_carry_pos = pos;
                    live_carry_val = 10000 + pos;
                } else {
                    staged_even_pos[static_cast<size_t>(m)] = -1;
                    live_carry_pos = -1;
                    live_carry_val = -1;
                }
            }

            for (int e = 0; e <= n; ++e) {
                ++total_cases;
                const int new_len = bp + e;
                const int want_pos = ((new_len & 1) == 1) ? (new_len - 1) : -1;
                const int32_t want_val = (want_pos >= 0) ? (10000 + want_pos) : -1;

                int got_pos = live_carry_pos;
                int32_t got_val = live_carry_val;
                if (new_len < bp + n) {
                    const auto plan = ds41::staged_swa::compute_staged_carry_source(
                        bp, bstart, n, new_len, live_carry_pos, pre_carry_pos);
                    switch (plan.source) {
                        case StagedCarrySource::Clear:
                            got_pos = -1;
                            got_val = -1;
                            break;
                        case StagedCarrySource::KeepLive:
                            break;
                        case StagedCarrySource::FromSnap:
                            got_pos = pre_carry_pos;
                            got_val = pre_carry_val;
                            break;
                        case StagedCarrySource::FromStagedRow:
                            CHECK(staged_even_pos[static_cast<size_t>(plan.staged_row_m)] == plan.target_even,
                                  "staged_even_pos mismatch bp=%d n=%d e=%d", bp, n, e);
                            got_pos = staged_even_pos[static_cast<size_t>(plan.staged_row_m)];
                            got_val = staged_even_val[static_cast<size_t>(plan.staged_row_m)];
                            break;
                        case StagedCarrySource::Missing:
                            CHECK(false, "unexpected Missing carry source bp=%d n=%d e=%d", bp, n, e);
                            break;
                    }
                }
                CHECK(got_pos == want_pos && got_val == want_val,
                      "carry mismatch bp=%d n=%d e=%d: got (%d,%d) want (%d,%d)",
                      bp, n, e, got_pos, got_val, want_pos, want_val);
            }
        }
    }
    std::printf("[PASS] exhaustive 2:1 staged carry proof: %d cases across even/odd parities, 0 mismatches\n",
                total_cases);
}

// 3. Consecutive multi-step mixed-slot accept+reject+wrap+reset stress test against sequential golden.
void test_multistep_staged_sequence_stress() {
    constexpr int kSlots = 4;
    struct SlotState {
        std::array<int32_t, kSwaWindow> ring{};
        int seq_len = 0;
        int carry_pos = -1;
        int32_t carry_val = -1;
        int comp_len_r2 = 0;
        int comp_len_r1 = 0;
        int reset_gen = 1;
    };
    std::array<SlotState, kSlots> gold{};
    std::array<SlotState, kSlots> sim{};

    std::mt19937 rng(0x57A6ED19u);
    const int k_choices[] = {0, 1, 7, 15, 16, 31, 63, 64, 95, 127, 128, 159, 191};
    int staged_steps = 0;
    int legacy_steps = 0;

    for (int step = 0; step < 600; ++step) {
        // Occasionally reset a slot and verify clean reuse.
        if (step > 0 && (step % 97) == 0) {
            const int rs = static_cast<int>(rng() % kSlots);
            gold[static_cast<size_t>(rs)] = SlotState{};
            gold[static_cast<size_t>(rs)].reset_gen = step + 2;
            sim[static_cast<size_t>(rs)] = gold[static_cast<size_t>(rs)];
        }

        // Build a valid multi-slot batch fitting M <= 192.
        std::vector<int32_t> v_slots, v_pos, snap_slots, snap_ks;
        int slot_ks[kSlots] = {-1, -1, -1, -1};
        int budget = ds41::staged_swa::kMaxStagedRows;
        const int active_slots = (rng() % 3 == 0) ? 1 : kSlots;
        const int start_slot = static_cast<int>(rng() % kSlots);
        for (int i = 0; i < active_slots; ++i) {
            const int s = (start_slot + i) % kSlots;
            const int remain_roots = active_slots - i;
            if (budget < remain_roots) break;
            const int max_k = budget - remain_roots;
            int k = k_choices[rng() % (sizeof(k_choices) / sizeof(k_choices[0]))];
            k = std::min(k, max_k);
            slot_ks[s] = k;
            const int bp = sim[static_cast<size_t>(s)].seq_len;
            for (int j = 0; j <= k; ++j) {
                v_slots.push_back(s);
                v_pos.push_back(bp + j);
            }
            if (k > 0) {
                snap_slots.push_back(s);
                snap_ks.push_back(k);
            }
            budget -= (k + 1);
        }

        const int M = static_cast<int>(v_slots.size());
        const bool staged = ds41::staged_swa::needs_staged_swa_pass(
            snap_ks.data(), static_cast<int>(snap_ks.size()));
        if (staged) ++staged_steps;
        else ++legacy_steps;

        int seq_lens[kSlots];
        for (int s = 0; s < kSlots; ++s) seq_lens[s] = sim[static_cast<size_t>(s)].seq_len;

        if (staged) {
            std::vector<StagedSlotSpan> spans;
            CHECK(ds41::staged_swa::validate_and_plan_staged_pass(
                      v_slots.data(), v_pos.data(), M,
                      snap_slots.data(), snap_ks.data(), static_cast<int>(snap_slots.size()),
                      kSlots, seq_lens, /*has_active_fork=*/false, spans),
                  "validate_and_plan_staged_pass failed at step %d M=%d", step, M);

            // Snapshot pre-pass carries.
            int snap_cpos[kSlots];
            int32_t snap_cval[kSlots];
            for (int s = 0; s < kSlots; ++s) {
                snap_cpos[s] = sim[static_cast<size_t>(s)].carry_pos;
                snap_cval[s] = sim[static_cast<size_t>(s)].carry_val;
            }

            // Forward pass: write SWA ONLY to staged_win, record even carries by global row m.
            std::array<int32_t, ds41::staged_swa::kMaxStagedRows> staged_win{};
            std::array<int32_t, ds41::staged_swa::kMaxStagedRows> staged_epos{};
            std::array<int32_t, ds41::staged_swa::kMaxStagedRows> staged_eslot{};
            std::array<int32_t, ds41::staged_swa::kMaxStagedRows> staged_eval{};
            staged_epos.fill(-1);
            staged_eslot.fill(-1);

            for (int m = 0; m < M; ++m) {
                const int s = v_slots[static_cast<size_t>(m)];
                const int p = v_pos[static_cast<size_t>(m)];
                const int32_t val = ring_val(s, p, sim[static_cast<size_t>(s)].reset_gen);
                staged_win[static_cast<size_t>(m)] = val;
                if ((p & 1) == 0) {
                    staged_epos[static_cast<size_t>(m)] = p;
                    staged_eslot[static_cast<size_t>(m)] = s;
                    staged_eval[static_cast<size_t>(m)] = val;
                    sim[static_cast<size_t>(s)].carry_pos = p;
                    sim[static_cast<size_t>(s)].carry_val = val;
                } else {
                    sim[static_cast<size_t>(s)].carry_pos = -1;
                    sim[static_cast<size_t>(s)].carry_val = -1;
                }
            }

            // Commit/rollback each participating slot with random e in [0..row_count].
            for (const auto& sp : spans) {
                const int e = (rng() % 11 == 0) ? 0
                            : (rng() % 4 == 0) ? sp.row_count
                            : static_cast<int>(rng() % static_cast<uint32_t>(sp.row_count + 1));
                const int new_len = sp.base_pos + e;
                int first_j = 0, keep_cnt = 0;
                CHECK(ds41::staged_swa::compute_staged_swa_commit_range(
                          sp.base_pos, sp.batch_start_row, sp.row_count, new_len, first_j, keep_cnt),
                      "commit_range failed step %d", step);
                auto& st = sim[static_cast<size_t>(sp.slot_id)];
                for (int t = 0; t < keep_cnt; ++t) {
                    const int j = first_j + t;
                    st.ring[static_cast<size_t>((sp.base_pos + j) & (kSwaWindow - 1))] =
                        staged_win[static_cast<size_t>(sp.batch_start_row + j)];
                }
                if (new_len < sp.base_pos + sp.row_count) {
                    const auto cp = ds41::staged_swa::compute_staged_carry_source(
                        sp.base_pos, sp.batch_start_row, sp.row_count, new_len,
                        st.carry_pos, snap_cpos[sp.slot_id]);
                    if (cp.source == StagedCarrySource::Clear) {
                        st.carry_pos = -1;
                        st.carry_val = -1;
                    } else if (cp.source == StagedCarrySource::FromSnap) {
                        st.carry_pos = snap_cpos[sp.slot_id];
                        st.carry_val = snap_cval[sp.slot_id];
                    } else if (cp.source == StagedCarrySource::FromStagedRow) {
                        CHECK(staged_eslot[static_cast<size_t>(cp.staged_row_m)] == sp.slot_id &&
                              staged_epos[static_cast<size_t>(cp.staged_row_m)] == cp.target_even,
                              "even journal mismatch step %d", step);
                        st.carry_pos = cp.target_even;
                        st.carry_val = staged_eval[static_cast<size_t>(cp.staged_row_m)];
                    } else if (cp.source == StagedCarrySource::Missing) {
                        CHECK(false, "Missing carry at step %d", step);
                    }
                }
                st.seq_len = new_len;
                st.comp_len_r2 = new_len / 2;
                st.comp_len_r1 = new_len;

                // Advance golden sequential state by exact e committed tokens.
                auto& g = gold[static_cast<size_t>(sp.slot_id)];
                for (int j = 0; j < e; ++j) {
                    const int p = g.seq_len;
                    const int32_t v = ring_val(sp.slot_id, p, g.reset_gen);
                    g.ring[static_cast<size_t>(p & (kSwaWindow - 1))] = v;
                    if ((p & 1) == 0) {
                        g.carry_pos = p;
                        g.carry_val = v;
                    } else {
                        g.carry_pos = -1;
                        g.carry_val = -1;
                    }
                    ++g.seq_len;
                }
                g.comp_len_r2 = g.seq_len / 2;
                g.comp_len_r1 = g.seq_len;
            }
        } else {
            // Legacy step (all K <= 15): advance both sequentially by random e.
            for (int s = 0; s < kSlots; ++s) {
                if (slot_ks[s] < 0) continue;
                const int e = static_cast<int>(rng() % static_cast<uint32_t>(slot_ks[s] + 2));
                for (int j = 0; j < e; ++j) {
                    const int p = gold[static_cast<size_t>(s)].seq_len;
                    const int32_t v = ring_val(s, p, gold[static_cast<size_t>(s)].reset_gen);
                    for (auto* arr : {&gold[static_cast<size_t>(s)], &sim[static_cast<size_t>(s)]}) {
                        arr->ring[static_cast<size_t>(p & (kSwaWindow - 1))] = v;
                        if ((p & 1) == 0) {
                            arr->carry_pos = p;
                            arr->carry_val = v;
                        } else {
                            arr->carry_pos = -1;
                            arr->carry_val = -1;
                        }
                        ++arr->seq_len;
                        arr->comp_len_r2 = arr->seq_len / 2;
                        arr->comp_len_r1 = arr->seq_len;
                    }
                }
            }
        }

        // Assert 0-ULP bit-exact equality across all 4 slots after EVERY step!
        for (int s = 0; s < kSlots; ++s) {
            CHECK(sim[static_cast<size_t>(s)].seq_len == gold[static_cast<size_t>(s)].seq_len &&
                  sim[static_cast<size_t>(s)].carry_pos == gold[static_cast<size_t>(s)].carry_pos &&
                  sim[static_cast<size_t>(s)].carry_val == gold[static_cast<size_t>(s)].carry_val &&
                  sim[static_cast<size_t>(s)].comp_len_r2 == gold[static_cast<size_t>(s)].comp_len_r2 &&
                  sim[static_cast<size_t>(s)].comp_len_r1 == gold[static_cast<size_t>(s)].comp_len_r1 &&
                  sim[static_cast<size_t>(s)].ring == gold[static_cast<size_t>(s)].ring,
                  "multi-step state divergence on slot %d at step %d", s, step);
        }
    }
    CHECK(staged_steps > 200 && legacy_steps > 20,
          "expected mix of staged (%d) and legacy (%d) steps", staged_steps, legacy_steps);
    std::printf("[PASS] multi-step stress: 600 steps (%d staged, %d legacy), 0 state diffs\n",
                staged_steps, legacy_steps);
}

// 4. Memory budget and fail-closed validation contract.
void test_memory_and_validation() {
    CHECK(ds41::staged_swa::staged_win_bytes(40) == 40ull * 192ull * 512ull * 2ull,
          "staged_win_bytes(40) unexpected");
    CHECK(ds41::staged_swa::staged_win_bytes(40) == 7864320ull, "expected exact 7.5 MiB SWA staging");
    CHECK(ds41::staged_swa::staged_even_vec_bytes() == 1179648ull, "expected exact 1.125 MiB per even vec");
    CHECK(ds41::staged_swa::staged_total_bytes(40) == 10228224ull, "expected exact 10,228,224 B total");

    // Fail-closed validation cases.
    std::vector<StagedSlotSpan> spans;
    const int seqs[4] = {10, 20, 30, 40};
    {
        // Valid single-slot K=191 (M=192)
        std::vector<int32_t> s(192, 2), p(192);
        for (int i = 0; i < 192; ++i) p[static_cast<size_t>(i)] = 30 + i;
        int32_t ss[1] = {2}, sk[1] = {191};
        CHECK(ds41::staged_swa::validate_and_plan_staged_pass(
                  s.data(), p.data(), 192, ss, sk, 1, 4, seqs, false, spans),
              "valid K=191 rejected");
        CHECK(spans.size() == 1u && spans[0].row_count == 192 && spans[0].batch_start_row == 0 &&
              spans[0].base_pos == 30 && spans[0].has_spec_snap, "span mismatch");
        // Reject when fork active
        CHECK(!ds41::staged_swa::validate_and_plan_staged_pass(
                  s.data(), p.data(), 192, ss, sk, 1, 4, seqs, true, spans),
              "active fork must be rejected");
        // Reject M > 192
        s.push_back(2); p.push_back(222);
        CHECK(!ds41::staged_swa::validate_and_plan_staged_pass(
                  s.data(), p.data(), 193, ss, sk, 1, 4, seqs, false, spans),
              "M=193 must be rejected");
    }
    {
        // Reject non-contiguous slot run (slot 0 split around slot 1)
        const int32_t s[3] = {0, 1, 0};
        const int32_t p[3] = {10, 20, 11};
        const int32_t ss[1] = {0}, sk[1] = {1};
        CHECK(!ds41::staged_swa::validate_and_plan_staged_pass(
                  s, p, 3, ss, sk, 1, 4, seqs, false, spans),
              "non-contiguous slot run must be rejected");
    }
    {
        // Reject snap_k + 1 > row_count
        const int32_t s[2] = {0, 0};
        const int32_t p[2] = {10, 11};
        const int32_t ss[1] = {0}, sk[1] = {2};
        CHECK(!ds41::staged_swa::validate_and_plan_staged_pass(
                  s, p, 2, ss, sk, 1, 4, seqs, false, spans),
              "snap_k exceeding row_count must be rejected");
    }
    {
        // Reject snap_k > kMaxCopyKLong
        const int32_t s[2] = {0, 0};
        const int32_t p[2] = {10, 11};
        const int32_t ss[1] = {0}, sk[1] = {ds41::staged_swa::kMaxCopyKLong + 1};
        CHECK(!ds41::staged_swa::validate_and_plan_staged_pass(
                  s, p, 2, ss, sk, 1, 4, seqs, false, spans),
              "snap_k > kMaxCopyKLong must be rejected");
    }
    std::printf("[PASS] memory footprint (%.2f MiB @ 40L, M=192) & fail-closed validation\n",
                static_cast<double>(ds41::staged_swa::staged_total_bytes(40)) / (1024.0 * 1024.0));
}

// 5. PromptLookup::find_span() & propose_long() up to K=191 and across 65,536-ring wrap.
void test_prompt_lookup_long_span() {
    auto pld = std::make_unique<ds41::pld::PromptLookup>();
    // Seed a 300-token unique pattern, then a distinct spacer, then repeat the first 24 tokens.
    std::vector<int32_t> pattern(300);
    for (int i = 0; i < 300; ++i) pattern[static_cast<size_t>(i)] = 1000 + i;
    pld->append_batch(pattern.data(), pattern.size());
    for (int i = 0; i < 20; ++i) pld->append(9000 + i);
    pld->append_batch(pattern.data(), 24u);

    int32_t out[ds41::staged_swa::kMaxCopyKLong]{};
    int match_len = 0;
    uint32_t dist = 0u;
    const int n = pld->propose_long(out, ds41::staged_swa::kMaxCopyKLong, match_len, &dist);
    CHECK(n == 191, "expected 191 long PLD tokens, got %d", n);
    CHECK(match_len == 24, "expected match_len=24, got %d", match_len);
    for (int j = 0; j < n; ++j) {
        CHECK(out[j] == pattern[static_cast<size_t>(24 + j)], "long PLD token %d mismatch", j);
    }

    // Wrap-around across W = 65536 boundary: place the pattern right across 65500..65800!
    pld->reset();
    for (uint32_t i = 0; i < 65500u; ++i) pld->append(500000 + static_cast<int32_t>(i));
    pld->append_batch(pattern.data(), pattern.size()); // spans indices 65500..65799 (wraps across 65536!)
    for (int i = 0; i < 30; ++i) pld->append(800000 + i);
    pld->append_batch(pattern.data(), 20u); // match ends at 65519, continuation wraps 65520..65710!

    std::memset(out, 0, sizeof(out));
    const int nw = pld->propose_long(out, ds41::staged_swa::kMaxCopyKLong, match_len, &dist);
    CHECK(nw == 191 && match_len == 20, "wrap-around long PLD failed: nw=%d match=%d", nw, match_len);
    for (int j = 0; j < nw; ++j) {
        CHECK(out[j] == pattern[static_cast<size_t>(20 + j)], "wrap-around token %d mismatch", j);
    }
    std::printf("[PASS] PromptLookup::propose_long (K=191 normal & 65536-ring wrap-around)\n");
}

// 6. DS41_EDIT_COPY_LONG env parsing, >32-token EditCopy::propose, high-M cost model & bucket snap.
void test_edit_copy_long_and_cost_model() {
    using ds41::edit_copy::Config;
    const auto cfg_with = [](const char* ec, const char* ecl, const char* ecc) {
        ec  ? ::setenv("DS41_EDIT_COPY", ec, 1)       : ::unsetenv("DS41_EDIT_COPY");
        ecl ? ::setenv("DS41_EDIT_COPY_LONG", ecl, 1) : ::unsetenv("DS41_EDIT_COPY_LONG");
        ecc ? ::setenv("DS41_EDIT_COPY_CHATS", ecc, 1): ::unsetenv("DS41_EDIT_COPY_CHATS");
        const Config c = Config::from_env(4);
        ::unsetenv("DS41_EDIT_COPY");
        ::unsetenv("DS41_EDIT_COPY_LONG");
        ::unsetenv("DS41_EDIT_COPY_CHATS");
        return c;
    };

    // Shipped defaults: W in {3, 4} enable long copy (127), W <= 2 stay 15/off.
    {
        const Config c = cfg_with(nullptr, nullptr, nullptr);
        CHECK(c.max_k == 127 && c.max_chats == 0 && c.long_enabled() && c.long_max_k == 127, "default W=4 config");
        const Config c3 = Config::from_env(3);
        const Config c2 = Config::from_env(2);
        const Config c1 = Config::from_env(1);
        CHECK(c3.max_k == 127 && c3.long_enabled() && c3.long_max_k == 127, "default W=3 enables 127");
        CHECK(c2.max_k == 15 && !c2.long_enabled() && c2.long_max_k == 0, "default W=2 stays 15");
        CHECK(c1.max_k == 15 && !c1.long_enabled() && c1.long_max_k == 0, "default W=1 stays 15");
    }
    {
        const Config c = cfg_with(nullptr, "0", "32");
        CHECK(c.max_k == 15 && c.max_chats == 8 && !c.long_enabled(), "long=0 caps chats at 8");
    }
    {
        const Config c = cfg_with(nullptr, "1", "16");
        CHECK(c.max_k == 127 && c.max_chats == 16 && c.long_enabled() && c.long_max_k == 127, "long=1");
    }
    {
        const Config c = cfg_with(nullptr, "191", "64");
        CHECK(c.max_k == 191 && c.max_chats == 64 && c.long_enabled(), "long=191 chats=64");
    }
    {
        const Config c = cfg_with(nullptr, "999", "128");
        CHECK(c.max_k == 191 && c.max_chats == 128 && c.several(128), "long=999 clamps to 191, chats up to 128");
    }
    {
        const Config c = cfg_with(nullptr, "999", "256");
        CHECK(c.max_k == 191 && c.max_chats == 128 && !c.several(129), "long=999 chats=256 clamps to 128");
    }
    {
        const Config c = cfg_with("0", "1", "16");
        CHECK(c.max_k == 0 && !c.long_enabled() && !c.several(4), "DS41_EDIT_COPY=0 disables all");
    }

    // Long EditCopy proposal (> 32 tokens, up to 191) + high-M cost model vs naive primary_ms.
    Toy toy;
    const char* verbs[] = {"alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf", "hotel"};
    const char* nouns[] = {"matrix", "vector", "tensor", "kernel", "buffer", "stream", "window", "cache"};
    std::string file_text = "// unique_module_header_v1.hpp\n#pragma once\nnamespace demo {\n";
    for (int i = 0; i < 60; ++i) {
        file_text += std::string("static int ") + verbs[i % 8] + "_" + nouns[(i / 8) % 8] + "_" +
                     std::to_string(i) + "(int arg" + std::to_string(i) + ") { return arg" +
                     std::to_string(i) + " * " + std::to_string(3 + (i % 7)) + " + " +
                     std::to_string(10 + i) + "; }\n";
    }
    const auto prompt_toks = toy.encode(file_text);
    CHECK(prompt_toks.size() > 300u, "toy encoded size %zu", prompt_toks.size());

    ds41::edit_copy::EditCopy ec(tokenizer(toy));
    ec.store_prompt(prompt_toks.data(), prompt_toks.size());
    for (int i = 0; i < 60; ++i) ec.append(prompt_toks[static_cast<size_t>(i)]);

    const auto d = ec.propose(191);
    CHECK(d.n >= 127, "expected long EditCopy draft >= 127 tokens, got %d", d.n);
    for (int j = 0; j < d.n; ++j) {
        CHECK(d.token[j] == prompt_toks[static_cast<size_t>(60 + j)], "EditCopy token %d mismatch", j);
    }

    const ds41::c1::TreeCostV2Config v2 = ds41::c1::TreeCostV2Config::from_env({}, 4);
    const double neural_rate = 5.0 / v2.primary_ms(5); // ~0.1675 tok/ms
    const double saved = ds41::edit_copy::drafter_ms(4, 5);
    const int k_primary = ds41::edit_copy::best_length(
        d, neural_rate, 1.0, 1.0 - ds41::edit_copy::kFrontMargin, 0.0,
        [&](int n) { return v2.primary_ms(n) - saved; });
    const int k_long = ds41::edit_copy::best_length(
        d, neural_rate, 1.0, 1.0 - ds41::edit_copy::kFrontMargin, 0.0,
        [&](int n) { return ds41::staged_swa::long_copy_step_ms(v2, n, 0.0, saved); });
    const int k_snapped = ds41::staged_swa::snap_long_copy_k(k_long, 191);

    CHECK(k_long >= 127 && k_primary >= 127,
          "expected confirmed verbatim copy to pick >= 127 under long_copy_step_ms (%d) and primary_ms (%d)",
          k_long, k_primary);
    // Live-calibrated M=16 -> M>=17 staged-SWA entry cliff prevents marginal false-positive copies
    // from crossing K > 15 while keeping high-confidence verbatim copies > 127.
    const double t_m16 = ds41::staged_swa::long_copy_step_ms(v2, ds41::kv_layout::kMaxCopyK, 0.0, 0.0);
    const double t_m17 = ds41::staged_swa::long_copy_step_ms(v2, ds41::kv_layout::kMaxCopyK + 1, 0.0, 0.0);
    CHECK(t_m17 - t_m16 >= ds41::staged_swa::kDefaultTp4StagedEntryMs + ds41::staged_swa::kDefaultTp4LongCopyMarginalMs - 1e-9,
          "expected M=16->17 staged-SWA transition cliff (%.2f -> %.2f)", t_m16, t_m17);
    {
        // Weak decaying draft (p=0.80 per token): must NOT cross K > 15 into staged-SWA!
        ds41::edit_copy::Draft weak_d{};
        weak_d.n = 64;
        for (int j = 0; j < weak_d.n; ++j) { weak_d.token[j] = 500 + j; weak_d.p[j] = 0.80f; }
        const int k_weak_long = ds41::edit_copy::best_length(
            weak_d, neural_rate, 1.0, 1.0 - ds41::edit_copy::kFrontMargin, 0.0,
            [&](int n) { return ds41::staged_swa::long_copy_step_ms(v2, n, 0.0, saved); });
        CHECK(k_weak_long <= ds41::kv_layout::kMaxCopyK,
              "weak p=0.80 draft must stay <= 15, got %d", k_weak_long);
    }
    CHECK(ds41::runtime::is_canonical_decode_bucket(k_snapped + 1),
          "snapped M=%d must be a canonical CUDA graph bucket", k_snapped + 1);
    CHECK(ds41::staged_swa::snap_long_copy_k(67, 191) == 63, "snap 67 -> 63");
    CHECK(ds41::staged_swa::snap_long_copy_k(191, 191) == 191, "snap 191 -> 191");
    CHECK(ds41::staged_swa::snap_long_copy_k(13, 191) == 13, "snap <=15 unchanged");

    // Exhaustive K <= 15 bit-exact parity with primary_ms() + global strict monotonicity (0..191)
    // + calibrated M=16->17 staged-SWA transition cliff across ws = {1, 2, 4}.
    for (int ws : {1, 2, 4}) {
        const auto cv = ds41::c1::TreeCostV2Config::from_env({}, ws);
        const double sv = ds41::edit_copy::drafter_ms(ws, 5);
        for (int k = 0; k <= ds41::kv_layout::kMaxCopyK; ++k) {
            const double got0 = ds41::staged_swa::long_copy_step_ms(cv, k, 0.0, 0.0);
            const double exp0 = std::max(5.0, cv.primary_ms(k));
            CHECK(got0 == exp0, "ws=%d k=%d long_copy_step_ms (%.6f) != primary_ms (%.6f)", ws, k, got0, exp0);
            const double got1 = ds41::staged_swa::long_copy_step_ms(cv, k, 0.5, sv);
            const double exp1 = std::max(5.0, cv.primary_ms(k) + 0.5 - sv);
            CHECK(got1 == exp1, "ws=%d k=%d shifted long_copy_step_ms (%.6f) != primary_ms (%.6f)", ws, k, got1, exp1);
        }
        for (int k = 0; k < ds41::staged_swa::kMaxCopyKLong; ++k) {
            const double t0 = ds41::staged_swa::long_copy_step_ms(cv, k, 0.0, 0.0);
            const double t1 = ds41::staged_swa::long_copy_step_ms(cv, k + 1, 0.0, 0.0);
            CHECK(t1 > t0, "ws=%d long_copy_step_ms non-monotonic at k=%d->%d (%.4f -> %.4f)",
                  ws, k, k + 1, t0, t1);
        }
        const double tk15 = ds41::staged_swa::long_copy_step_ms(cv, ds41::kv_layout::kMaxCopyK, 0.0, 0.0);
        const double tk16 = ds41::staged_swa::long_copy_step_ms(cv, ds41::kv_layout::kMaxCopyK + 1, 0.0, 0.0);
        CHECK(tk16 - tk15 >= ds41::staged_swa::kDefaultTp4StagedEntryMs,
              "ws=%d missing staged-SWA entry cliff at k=15->16 (%.4f -> %.4f)", ws, tk15, tk16);
    }
    // Structured-like K <= 15 draft must select identical length under long_copy_step_ms vs primary_ms.
    {
        ds41::edit_copy::Draft short_d{};
        short_d.n = 15;
        for (int j = 0; j < short_d.n; ++j) {
            short_d.token[j] = 100 + j;
            short_d.p[j] = (j < 6) ? 0.90f : 0.78f;
        }
        const int kp = ds41::edit_copy::best_length(
            short_d, neural_rate, 1.0, 1.0 - ds41::edit_copy::kFrontMargin, 0.0,
            [&](int n) { return v2.primary_ms(n) - saved; });
        const int kl = ds41::edit_copy::best_length(
            short_d, neural_rate, 1.0, 1.0 - ds41::edit_copy::kFrontMargin, 0.0,
            [&](int n) { return ds41::staged_swa::long_copy_step_ms(v2, n, 0.0, saved); });
        CHECK(kp == kl, "K<=15 best_length diverged under long_copy_step_ms: kp=%d kl=%d", kp, kl);
    }

    // Verify DS41_EDIT_COPY_LONG composes cleanly with DS41_EDIT_COPY_JSON.
    {
        ::setenv("DS41_EDIT_COPY_LONG", "1", 1);
        ::setenv("DS41_EDIT_COPY_JSON", "1", 1);
        const Config cj = Config::from_env(4);
        ::unsetenv("DS41_EDIT_COPY_LONG");
        ::unsetenv("DS41_EDIT_COPY_JSON");
        CHECK(cj.long_enabled() && cj.max_k == 127 && cj.json_escape, "LONG + JSON compose cleanly");
    }

    std::printf("[PASS] EditCopy long proposal (d.n=%d, k_primary=%d, k_long=%d -> snapped=%d, M=%d)\n",
                d.n, k_primary, k_long, k_snapped, k_snapped + 1);
}

// 7. Multi-slot front-of-step copy bypass planner (C=16 all-copy, C=16 mixed, C=64, fairness).
void test_front_multislot_copy_bypass() {
    using ds41::staged_swa::FrontCopyCandidate;
    using ds41::staged_swa::FrontCopyDecision;

    auto make_strong_cand = [](int len, float p_tok, int planned_neural_k, float neural_acc) {
        FrontCopyCandidate c{};
        c.eligible = true;
        c.room = len;
        c.planned_neural_k = planned_neural_k;
        c.expected_neural_acc = neural_acc;
        c.tokens.resize(static_cast<size_t>(len));
        c.cum_survival.resize(static_cast<size_t>(len));
        float s = 1.0f;
        for (int j = 0; j < len; ++j) {
            c.tokens[static_cast<size_t>(j)] = 100 + j;
            s *= p_tok;
            c.cum_survival[static_cast<size_t>(j)] = s;
        }
        return c;
    };

    // Case A: C=16 all-copy -> all 16 bypass DSpark (0 neural slots!), M=192 filled with 16x11 drafts!
    {
        std::vector<FrontCopyCandidate> cands(16);
        for (int i = 0; i < 16; ++i) cands[static_cast<size_t>(i)] = make_strong_cand(64, 0.99f, 5, 3.0f);
        std::vector<FrontCopyDecision> decs;
        const auto sum = ds41::staged_swa::plan_front_multislot_copies(
            cands, /*verify_limit=*/192, /*min_copy_k=*/2, /*row_worth=*/0.5f,
            /*front_margin=*/0.2, /*epoch=*/0u, decs);
        CHECK(sum.all_slots_bypass && sum.winners == 16 && sum.remaining_neural == 0,
              "C=16 all-copy should bypass DSpark for all 16 slots (winners=%d, rem=%d)",
              sum.winners, sum.remaining_neural);
        CHECK(sum.total_copy_rows == 176, "expected 176 copy rows (M=192), got %d", sum.total_copy_rows);
        for (int i = 0; i < 16; ++i) {
            CHECK(decs[static_cast<size_t>(i)].bypass_neural && decs[static_cast<size_t>(i)].chosen_k == 11,
                  "slot %d expected bypass K=11, got %d", i, decs[static_cast<size_t>(i)].chosen_k);
        }
    }

    // Case B: C=16 mixed (8 strong copy + 8 neural) -> 8 bypass, 8 keep neural, total rows <= 192!
    {
        std::vector<FrontCopyCandidate> cands(16);
        for (int i = 0; i < 8; ++i) cands[static_cast<size_t>(i)] = make_strong_cand(64, 0.985f, 5, 2.5f);
        for (int i = 8; i < 16; ++i) {
            cands[static_cast<size_t>(i)].eligible = false;
            cands[static_cast<size_t>(i)].planned_neural_k = 5;
            cands[static_cast<size_t>(i)].expected_neural_acc = 3.0f;
        }
        std::vector<FrontCopyDecision> decs;
        const auto sum = ds41::staged_swa::plan_front_multislot_copies(
            cands, 192, 2, 0.5f, 0.2, 3u, decs);
        CHECK(!sum.all_slots_bypass && sum.winners == 8 && sum.remaining_neural == 8,
              "C=16 mixed expected 8/8, got %d/%d", sum.winners, sum.remaining_neural);
        // 192 - 16 roots - 8*5 neural = 136 spare rows across 8 copy winners -> 17 drafts each!
        CHECK(sum.total_copy_rows == 136, "expected 136 copy rows, got %d", sum.total_copy_rows);
        for (int i = 0; i < 8; ++i) {
            CHECK(decs[static_cast<size_t>(i)].bypass_neural && decs[static_cast<size_t>(i)].chosen_k == 17,
                  "copy winner %d expected K=17 (>15!), got %d", i, decs[static_cast<size_t>(i)].chosen_k);
        }
        for (int i = 8; i < 16; ++i) {
            CHECK(!decs[static_cast<size_t>(i)].bypass_neural, "neural slot %d must not bypass", i);
        }
    }

    // Case C: C=64 all-copy at verify_limit=192 -> 64 roots + 128 copy drafts (K=2 each), 0 overflow!
    {
        std::vector<FrontCopyCandidate> cands(64);
        for (int i = 0; i < 64; ++i) cands[static_cast<size_t>(i)] = make_strong_cand(32, 0.99f, 2, 1.2f);
        std::vector<FrontCopyDecision> decs;
        const auto sum = ds41::staged_swa::plan_front_multislot_copies(
            cands, 192, 2, 0.5f, 0.2, 7u, decs);
        CHECK(sum.all_slots_bypass && sum.winners == 64 && sum.total_copy_rows == 128,
              "C=64 all-copy expected 64 winners / 128 rows, got %d / %d", sum.winners, sum.total_copy_rows);
    }

    // Case D: Weak copy candidate fails front_margin -> cleanly falls back to neural!
    {
        std::vector<FrontCopyCandidate> cands(2);
        cands[0] = make_strong_cand(2, 0.80f, 5, 3.5f); // useful = 0.80 + 0.64 = 1.44 < 3.5 + 0.2
        cands[1] = make_strong_cand(32, 0.99f, 5, 2.0f);
        std::vector<FrontCopyDecision> decs;
        const auto sum = ds41::staged_swa::plan_front_multislot_copies(
            cands, 192, 2, 0.5f, 0.2, 0u, decs);
        CHECK(sum.winners == 1 && !decs[0].bypass_neural && decs[1].bypass_neural && decs[1].chosen_k == 32,
              "weak copy must fall back to neural while strong copy wins");
    }

    // Case E: Epoch rotation fairness on uneven spare rows.
    {
        std::vector<FrontCopyCandidate> cands(4);
        for (int i = 0; i < 4; ++i) cands[static_cast<size_t>(i)] = make_strong_cand(16, 0.99f, 3, 1.5f);
        // verify_limit = 4 roots + 13 drafts -> one slot gets 4, three get 3; winner rotates with epoch!
        int bonus_slot[4] = {-1, -1, -1, -1};
        for (uint64_t ep = 0; ep < 4; ++ep) {
            std::vector<FrontCopyDecision> decs;
            (void)ds41::staged_swa::plan_front_multislot_copies(cands, 17, 2, 0.5f, 0.2, ep, decs);
            for (int i = 0; i < 4; ++i) {
                if (decs[static_cast<size_t>(i)].chosen_k == 4) bonus_slot[ep] = i;
            }
        }
        CHECK(bonus_slot[0] == 0 && bonus_slot[1] == 1 && bonus_slot[2] == 2 && bonus_slot[3] == 3,
              "epoch rotation failed: %d,%d,%d,%d", bonus_slot[0], bonus_slot[1], bonus_slot[2], bonus_slot[3]);
    }
    // Case F: Active-128 (128 chats, ordinary M<=512 cap with room<=15) distributes spare rows cleanly.
    {
        std::vector<FrontCopyCandidate> cands(128);
        for (int i = 0; i < 128; ++i) {
            cands[static_cast<size_t>(i)] = make_strong_cand(ds41::kv_layout::kMaxCopyK, 0.90f, 3, 2.0f);
        }
        std::vector<FrontCopyDecision> decs;
        const auto sum = ds41::staged_swa::plan_front_multislot_copies(
            cands, /*verify_limit=*/512, 2, 0.5f, 0.2, 0ULL, decs);
        CHECK(sum.winners == 128 && sum.all_slots_bypass && sum.total_copy_rows == 384,
              "128-chat front copy fills 384 spare rows (M=512 total): got w=%d rows=%d",
              sum.winners, sum.total_copy_rows);
        for (int i = 0; i < 128; ++i) {
            CHECK(decs[static_cast<size_t>(i)].chosen_k == 3, "128-chat fair share k=3 at slot %d", i);
        }
    }
    // Case G: Tight-budget atomic min_copy_k admission (B=128, planned_neural_k=1) — zero row overflow
    // and no wasted 1-row grants when spare_rows allows K=2 on winners.
    {
        std::vector<FrontCopyCandidate> cands(128);
        for (int i = 0; i < 64; ++i) cands[static_cast<size_t>(i)] = make_strong_cand(15, 0.99f, 1, 0.8f);
        for (int i = 64; i < 128; ++i) {
            cands[static_cast<size_t>(i)].eligible = false;
            cands[static_cast<size_t>(i)].planned_neural_k = 1;
            cands[static_cast<size_t>(i)].expected_neural_acc = 0.8f;
        }
        // verify_limit=256: 128 roots + 128 planned neural = 256 (0 headroom -> delta +1 cannot steal neural rows).
        std::vector<FrontCopyDecision> decs256;
        const auto s256 = ds41::staged_swa::plan_front_multislot_copies(
            cands, /*verify_limit=*/256, 2, 0.5f, 0.2, 0ULL, decs256);
        int total256 = 128;
        for (int i = 0; i < 128; ++i) {
            total256 += decs256[static_cast<size_t>(i)].bypass_neural
                ? decs256[static_cast<size_t>(i)].chosen_k : cands[static_cast<size_t>(i)].planned_neural_k;
        }
        CHECK(s256.winners == 0 && total256 <= 256,
              "B=128 verify_limit=256 zero headroom must not overflow (w=%d total=%d)", s256.winners, total256);

        // verify_limit=320: headroom=64 -> all 64 copy winners atomically admitted at K=2 (total=320)!
        std::vector<FrontCopyDecision> decs320;
        const auto s320 = ds41::staged_swa::plan_front_multislot_copies(
            cands, /*verify_limit=*/320, 2, 0.5f, 0.2, 0ULL, decs320);
        int total320 = 128;
        for (int i = 0; i < 128; ++i) {
            total320 += decs320[static_cast<size_t>(i)].bypass_neural
                ? decs320[static_cast<size_t>(i)].chosen_k : cands[static_cast<size_t>(i)].planned_neural_k;
        }
        CHECK(s320.winners == 64 && s320.total_copy_rows == 128 && total320 == 320,
              "B=128 verify_limit=320 admits all 64 copy winners at K=2 (w=%d rows=%d total=%d)",
              s320.winners, s320.total_copy_rows, total320);

        // Over-reserved neural cap (B=16, planned_neural_k=5 -> 80 neural rows > row_budget 48 / 64):
        // row-saving copy swaps (delta = 2 - 5 = -3 <= 0) must still admit all 16 copy winners!
        std::vector<FrontCopyCandidate> c16_over(16);
        for (int i = 0; i < 16; ++i) c16_over[static_cast<size_t>(i)] = make_strong_cand(15, 0.99f, 5, 3.0f);
        for (int vlim : {64, 80, 95}) {
            std::vector<FrontCopyDecision> decs_over;
            const auto so = ds41::staged_swa::plan_front_multislot_copies(
                c16_over, /*verify_limit=*/vlim, 2, 0.5f, 0.2, 0ULL, decs_over);
            CHECK(so.all_slots_bypass && so.winners == 16 && so.total_copy_rows == vlim - 16,
                  "B=16 over-reserved vlim=%d must admit all 16 copy winners (w=%d rows=%d)",
                  vlim, so.winners, so.total_copy_rows);
        }
    }
    // Case H: materialize_unselected_copy_previews honors neural_slot_k and verifies exact budget.
    {
        std::vector<FrontCopyCandidate> previews(16);
        std::vector<int> neural_k(16, 0);
        for (int i = 0; i < 8; ++i) previews[static_cast<size_t>(i)] = make_strong_cand(12, 0.99f, 0, 0.0f);
        for (int i = 8; i < 16; ++i) {
            previews[static_cast<size_t>(i)] = make_strong_cand(12, 0.99f, 5, 2.0f);
            neural_k[static_cast<size_t>(i)] = 5; // selected for neural -> must NOT be overwritten
        }
        std::vector<FrontCopyDecision> decs;
        const auto sum = ds41::staged_swa::materialize_unselected_copy_previews(
            previews, neural_k, /*verify_limit=*/192, 2, 0.5f, 0ULL, decs);
        CHECK(sum.winners == 8 && sum.remaining_neural == 8 && sum.total_copy_rows == 96,
              "C=16 mixed materialize: w=%d rem=%d rows=%d", sum.winners, sum.remaining_neural, sum.total_copy_rows);
        for (int i = 0; i < 8; ++i) {
            CHECK(decs[static_cast<size_t>(i)].bypass_neural && decs[static_cast<size_t>(i)].chosen_k == 12,
                  "unselected copy slot %d materialized K=12", i);
        }
        for (int i = 8; i < 16; ++i) {
            CHECK(!decs[static_cast<size_t>(i)].bypass_neural, "selected neural slot %d untouched", i);
        }
    }
    std::printf("[PASS] multi-slot front-of-step copy bypass (C=16 all-copy/mixed, C=64, C=128, fairness, materialize)\n");
}

} // namespace

int main() {
    test_exhaustive_staged_swa_proof();
    test_exhaustive_staged_carry_proof();
    test_multistep_staged_sequence_stress();
    test_memory_and_validation();
    test_prompt_lookup_long_span();
    test_edit_copy_long_and_cost_model();
    test_front_multislot_copy_bypass();
    if (g_fail != 0) {
        std::fprintf(stderr, "FAILED with %d errors\n", g_fail);
        return 1;
    }
    std::printf("ALL staged SWA & long-copy host tests PASSED\n");
    return 0;
}
