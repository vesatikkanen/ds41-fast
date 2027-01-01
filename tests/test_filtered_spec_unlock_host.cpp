// tests/test_filtered_spec_unlock_host.cpp
// Exhaustive host + ASan/UBSan verification for filtered speculative decoding unlock
// (top_p < 1.0, top_k > 0, min_p > 0 at T > 0, plus T = 0 greedy and unfiltered controls).
//
// Runs the exact shipped engine & runtime code extracted from src/engine/12_step_tp4.cuh,
// src/engine/01_request_state.cuh, and src/runtime/35_slot_state.cuh (via tests/extract_methods.py),
// proving:
//   1. Bit-exact (0-ULP token_id + FP64 score bits) equivalence between K = 0 single-step exact
//      filtered decoding and K = 5..32 speculative decoding with:
//        - Multi-branch sibling forks (F = 1..4, Topology 2A distinct depths & 2B width-3 same depth)
//        - Y-tree continuations (flen = 2..3)
//        - UnionTree copy continuations (flen = 2..15)
//        - EditCopy long linear drafts (K = 1..32, including M > token_list::kMaxRows = 64 fallback)
//        - WPR-v2 stale-row recording & multi-depth promotion with filtered (top_p, top_k)
//        - Pass-list settlement (`row_params` setting top_k = kWanted on fork rows)
//        - Filter-aware DSpark Top8SwitchConfig::select_for_top_p(r.filter.top_p)
//      across W = 1..4, T = 0 and T > 0 (0.7, 1.0), top_p = 0.95, top_k = 40, min_p = 0.05, and combos.
//   2. Statistical TVD = 0.0 chi-square proof (200,000 draws/filter) with active forks & Y-tree
//      (0 out-of-support tokens, |z| < 4.0) + negative control proving omitting Stage-2
//      check_winning_fork_locked causes out-of-support tokens and |z| >> 10.
//   3. Zero regression for unfiltered requests (top_p = 1.0, top_k = 0, min_p = 0.0):
//      0 commands, 0 gathers, fork_checked == false, row_params top_k == 0.
//   4. Adversarial edge cases:
//      - Cold-shield live prefix cuts at a == slot_live - 1 (fork hit MUST still settle!) and cut_hit == 1
//      - EOS stop on primary rejection (ignore_eos = false vs true)
//      - max_tokens truncation inside primary and inside multi-row fork continuation
//      - Free leading grammar tokens (first_checked > generated) including last_token disarm on fork row 0
//      - Active grammar (r.grammar.checks(generated) == true) stays isolated from Stage-2 fork settle
//      - Faulted primary / winning fork / unreachable fork rows & Stage-2 gather failure propagation
#include "ds41_c1_adaptive_depth.hpp"
#include "ds41_config.h"
#include "ds41_fast.h"
#include "ds41_grammar_mask.hpp"
#include "ds41_gumbel_top8_switch.hpp"
#include "ds41_hybrid_toprace.hpp"
#include "ds41_numeric_guard.hpp"
#include "ds41_sampler.hpp"
#include "ds41_token_list.hpp"
#include "ds41_tp2_cold_shield.hpp"
#include "ds41_tp_layout.hpp"
#include "token_list_model.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <random>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

#define REQUIRE(...)                                                                           \
    do {                                                                                       \
        if (!(__VA_ARGS__)) {                                                                  \
            std::fprintf(stderr, "FAIL %s:%d %s\n", __FILE__, __LINE__, #__VA_ARGS__);         \
            std::exit(1);                                                                      \
        }                                                                                      \
    } while (0)

namespace ds41::runtime {
struct TokenSampleOutput {
    int32_t token_id   = -1;
    double  best_score = 0.0;
    bool faulted() const noexcept { return numeric_guard::score_faulted(best_score); }
};
} // namespace ds41::runtime

namespace filtered_unlock {

constexpr int32_t kVocabSize  = 608;
constexpr int     kHiddenSize = ds41::kHiddenSize;
constexpr int     kHcMult     = ds41::kHcMult;
constexpr float   kRmsNormEps = 1e-6f;
constexpr int32_t kEos        = 1;
constexpr ds41::tp::Range small_range(int rank, int world) {
    return ds41::tp::split_blocks(kVocabSize, ds41::tp::kScaleBlock, rank, world);
}
using ds41::runtime::TokenSampleOutput;

struct Counts {
    long commands     = 0;
    long command_rows = 0;
    long launches     = 0;
    long copies       = 0;
};
thread_local Counts g_count;

// --- Simulated GPU primitives for extracted runtime code ---
using cudaError_t   = int;
using cudaStream_t  = int;
using __nv_bfloat16 = uint16_t;
constexpr int cudaSuccess = 0, cudaMemcpyDeviceToDevice = 0, cudaMemcpyHostToDevice = 1, cudaMemcpyDeviceToHost = 2;
thread_local int g_pending_error = 0;
int cudaMemcpyAsync(void* to, const void* from, size_t n, int, cudaStream_t) {
    ++g_count.copies;
    std::memcpy(to, from, n);
    return 0;
}
int cudaMemcpy2DAsync(void* to, size_t to_pitch, const void* from, size_t from_pitch, size_t width, size_t height, int, cudaStream_t) {
    ++g_count.copies;
    REQUIRE(width <= to_pitch && width <= from_pitch);
    for (size_t i = 0; i < height; ++i) {
        std::memcpy(static_cast<char*>(to) + i * to_pitch, static_cast<const char*>(from) + i * from_pitch, width);
    }
    return 0;
}
int cudaStreamSynchronize(cudaStream_t) { return 0; }
int cudaGetLastError() { return g_pending_error; }
const char* cudaGetErrorString(int) { return "sim CUDA error"; }
#include "filtered_spec_cuda.inc"
void launch(int, int, int, cudaStream_t) { ++g_count.launches; }

// Deterministic synthetic language model: produces peaked + flat + tied distributions so
// top_p=0.95, top_k=40, and min_p=0.05 frequently alter the unfiltered winner.
thread_local uint64_t g_poison_state = 0ULL;
float logit_of(uint64_t h, int32_t token) {
    if (h == 0ULL) return 0.0f;
    if (g_poison_state != 0ULL && h == g_poison_state && token == static_cast<int32_t>(h % kVocabSize)) {
        return std::nanf("");
    }
    uint64_t x = (h + static_cast<uint64_t>(token) * 0x9E3779B97F4A7C15ULL) * 0xBF58476D1CE4E5B9ULL;
    x ^= x >> 31;
    // Mix of high-logit head tokens, moderate tail, and ties.
    const int bucket = static_cast<int>(x % 128u);
    if (bucket == 0) return 5.0f + static_cast<float>((x >> 16) % 7u) * 0.35f;
    if (bucket < 5)  return 2.5f + static_cast<float>((x >> 16) % 5u) * 0.25f;
    if (bucket < 24) return 0.5f + static_cast<float>((x >> 16) % 6u) * 0.25f;
    return -3.0f - static_cast<float>((x >> 20) % 12u) * 0.4f;
}

uint64_t state_of(const std::vector<int32_t>& seq, uint64_t salt) {
    uint64_t h = salt ^ 0xA0761D6478BD642FULL;
    for (int32_t t : seq) {
        h = (h ^ static_cast<uint64_t>(t + 17)) * 0x9E3779B97F4A7C15ULL;
    }
    h ^= h >> 29;
    return h == 0ULL ? 1ULL : h;
}

struct Weight { const void* data = nullptr; int dtype = 0; int rows = 0; bool valid() const { return true; } };
struct Weights {
    int world = 1, me = 0;
    Weight norm, head;
    const Weight& final_norm() const { return norm; }
    const Weight& head_weight() const { return head; }
    int world_size() const { return world; }
    int rank() const { return me; }
    int head_vocab_offset() const { return static_cast<int>(small_range(me, world).first); }
};
struct DistributedArgmaxCandidate { double score = -1e300; int32_t token_id = 0, pad = 0; };
constexpr int kWorldSize = 4;
struct TcDecodeGemvScopeGuard { template <class... A> explicit TcDecodeGemvScopeGuard(A&&...) {} };
thread_local int g_head_offset = 0;

void rt_mhc_pre_mix_rmsnorm_kernel(const uint16_t* h4, const float* mix, const void*, int, uint16_t* x, int n, int hidden, float) {
    for (int i = 0; i < n; ++i) {
        REQUIRE(mix[i * kHcMult] == 1.0f && mix[i * kHcMult + 1] == 0.0f);
        std::memcpy(x + i * hidden, h4 + i * kHcMult * hidden, static_cast<size_t>(hidden) * sizeof(uint16_t));
    }
}
template <bool, int>
int launch_linear_dense(const uint16_t* x, const void*, int, float* out, int n, int rows, int hidden, float, void*, cudaStream_t) {
    ++g_count.launches;
    for (int i = 0; i < n; ++i) {
        uint64_t h = 0ULL;
        std::memcpy(&h, x + i * hidden, sizeof(h));
        for (int v = 0; v < rows; ++v) out[i * rows + v] = logit_of(h, g_head_offset + v);
    }
    return 0;
}
template <bool>
void rt_lm_head_local_argmax_kernel(const float* logits, const uint64_t* seeds, const uint64_t* pos, const float* temps, double* score,
                                    int32_t* id, int n, int rows, int offset, const uint16_t* hidden, const uint32_t* masks, const uint8_t* active, int words) {
    for (int i = 0; i < n; ++i) {
        const auto r = ds41::grammar::sample_masked_shard_exact(
            logits + i * rows, rows, offset, pos[i], ds41::SampleParams{seeds[i], temps[i], 1.0f, 0},
            active[i] ? masks + i * words : nullptr, static_cast<uint32_t>(words));
        const auto* x = hidden + i * kHiddenSize;
        const bool zero = std::all_of(x, x + kHiddenSize, [](auto v) { return v == 0; });
        score[i] = zero ? ds41::numeric_guard::fault_score() : r.score;
        id[i]    = r.token_id;
    }
}
void rt_lm_head_pack_arg_cands_kernel(const double* score, const int32_t* id, DistributedArgmaxCandidate* best, int n) {
    for (int i = 0; i < n; ++i) best[i] = {score[i], id[i], 0};
}

class Ds41Tp4Runtime {
public:
    struct MaskedDrawInput {
        static constexpr int kRows = ds41::grammar::kMaxMaskedRows;
        uint64_t seeds[kRows];
        uint64_t pos[kRows];
        float    temps[kRows];
        float    pre_mix[kRows][kHcMult];
        uint8_t  active[kRows];
        uint32_t masks[kRows * ds41::grammar::vocab_words(kVocabSize)];
    };
    struct MaskedDrawDevice {
        MaskedDrawInput in;
        uint16_t h4[MaskedDrawInput::kRows][kHcMult][kHiddenSize];
        uint16_t x_norm[MaskedDrawInput::kRows][kHiddenSize];
        double   scores[MaskedDrawInput::kRows];
        int32_t  ids[MaskedDrawInput::kRows];
    };
    struct MaskedDrawHost { MaskedDrawInput in; DistributedArgmaxCandidate best[MaskedDrawInput::kRows]; };

    bool sample_rows_masked(const ds41::grammar::MaskedRow* rows, int n, const uint32_t* masks, TokenSampleOutput* out,
                            std::string* err_out = nullptr, bool* fault_witness = nullptr);
    bool gather_row_logits(const ds41::grammar::MaskedRow* rows, int n, const float** out, std::string* err_out = nullptr);
    bool stored_rows_ready(const ds41::grammar::MaskedRow* rows, int n, std::string* err_out);
    template <class Check>
    bool queue_stored_rows(const ds41::grammar::MaskedRow* rows, int n, size_t mask_words, float* d_logits, const Check& check);
    template <class Queue>
    bool run_stored_rows(const Queue& queue, bool gather, std::string* err_out);
    bool vote_all_ranks(bool local_ok, bool* all_ok, bool work_queued = false);

    bool masked_draws_ready() const { return true; }
    bool row_logits_ready() const { return true; }
    bool reduce_lm_head_argmax(DistributedArgmaxCandidate* cands, int M, uint32_t seq) {
        return comm_.allreduce_argmax && comm_.allreduce_argmax(cands, M, seq);
    }
    bool teardown_quarantined() const { return false; }
    void mark_teardown_quarantined() {}
    bool slot_state_faulted_at(int, int) const { return false; }
    bool last_row_faulted(int) const { return false; }

    std::vector<ds41::token_list::List> lists; // [row * world + rank]
    ds41::token_list::View token_lists(int batch_row) const {
        const size_t world = static_cast<size_t>(weights_->world_size());
        if (batch_row < 0 || batch_row >= ds41::token_list::kMaxRows ||
            static_cast<size_t>(batch_row) * world + world > lists.size()) {
            return {};
        }
        return {lists.data() + static_cast<size_t>(batch_row) * world, 1, static_cast<int>(world)};
    }
    int  freeze_tc_decode_gemv() const { return 0; }
    bool initialized_ = true;
    struct { int max_slots = 64; } cfg_;
    struct {
        std::function<bool(DistributedArgmaxCandidate*, int, uint32_t)> allreduce_argmax;
        std::function<bool()> check_fault;
        std::function<bool(bool, bool*, uint32_t, bool)> vote_bool;
        std::function<bool(const void*, void*, size_t, uint32_t)> allgather_host_small;
        std::function<bool(const void*, void*, size_t, cudaStream_t, uint32_t)> allgather_bytes;
    } comm_;
    Weights weights_store;
    Weights* weights_ = &weights_store;
    int dspark_last_batch_m_ = 0, dspark_max_tap_rows_ = 2048, tc_decode_gemv_ = 1, batch_invariant_exact_ = 1;
    uint32_t comm_seq_ = 0;
    cudaStream_t stream_ = 0;
    std::vector<uint16_t> batch_hidden, slot_hidden;
    std::vector<float> logits_store, row_store;
    std::unique_ptr<MaskedDrawDevice> device = std::make_unique<MaskedDrawDevice>();
    std::unique_ptr<MaskedDrawHost>   host   = std::make_unique<MaskedDrawHost>();
    const uint16_t* d_batch_last_hidden_ = nullptr;
    const uint16_t* d_slot_last_hidden_  = nullptr;
    struct { bool hidden_valid(int, int) const noexcept { return true; } } batch_row_validity_{};
    MaskedDrawDevice* d_masked_ = device.get();
    MaskedDrawHost*   h_masked_ = host.get();
    float* d_masked_logits_ = nullptr;
    float* h_row_logits_    = nullptr;
};
#include "filtered_spec_runtime.inc"

struct Cluster {
    bool fail_next_cmd = false;
    bool open = false;
    bool broadcast_masked_rows(const ds41::grammar::MaskedRow*, int n, const uint32_t* masks, uint32_t words) {
        REQUIRE(!open && n >= 1 && n <= ds41::grammar::kMaxMaskedRows && (masks == nullptr) == (words == 0u));
        if (fail_next_cmd) {
            fail_next_cmd = false;
            return false;
        }
        open = true;
        ++g_count.commands;
        g_count.command_rows += n;
        return true;
    }
    void note_collective_sync() { open = false; }
};

struct ActiveReq {
    ds41_req_params_t params{};
    std::vector<int32_t> prompt;
    int32_t slot_id = -1, next_pos = 0, generated = 0;
    bool ignore_eos = false;
    ds41::numeric_guard::Fault fault = ds41::numeric_guard::Fault::kNone;
    ds41::grammar::GrammarController grammar;
    ds41::TokenFilter filter;
    ds41::gumbel_top8::WrongPathReuseState wpr_state{};
    bool faulted() const { return fault != ds41::numeric_guard::Fault::kNone; }
#include "filtered_spec_request.inc"
};

struct ds41_engine_t {
    bool redraw_test = false;
    bool pass_lists  = true;
    Cluster cluster;
    Ds41Tp4Runtime& tp4_runtime;
    std::unordered_map<uint64_t, ActiveReq> reqs;
    struct { int calls = 0; void first_token(uint64_t, int32_t, int32_t, int, double) { ++calls; } } spec_trace;
    struct {
        std::vector<ds41::grammar::SampledPath<TokenSampleOutput>> grammar_paths, filter_paths;
        ds41::grammar::MaskedRedraw<TokenSampleOutput>   grammar_redraw;
        ds41::grammar::FilteredRedraw<TokenSampleOutput> filter_redraw;
        int    redrawn   = 0;
        double redraw_ms = 0.0;
        std::vector<ds41::grammar::MaskedRow> test_rows;
        std::vector<const TokenSampleOutput*> test_want;
        uint64_t test_lists = 0u, test_pass[std::size(ds41::grammar::kRedrawTestFilters)]{};
        uint64_t test_equal = 0u, test_apart = 0u, test_filtered = 0u, test_short[std::size(ds41::grammar::kRedrawTestFilters)]{};
    } decode_scratch;
    explicit ds41_engine_t(Ds41Tp4Runtime& r) : tp4_runtime(r) {}
};
#include "filtered_spec_engine.inc"

// Configure single-process multi-rank simulator for `world` ranks (1..4).
void setup_runtime_for_world(Ds41Tp4Runtime& rt, int world) {
    rt.weights_store = {world, 0, {}, {}};
    rt.weights_store.head.rows = static_cast<int>(small_range(0, world).size());
    rt.logits_store.assign(static_cast<size_t>(ds41::grammar::kMaxMaskedRows * world) * small_range(0, world).size(), 0.0f);
    rt.row_store.assign(static_cast<size_t>(ds41::grammar::kMaxMaskedRows) * static_cast<size_t>(kVocabSize), 0.0f);
    rt.d_masked_logits_ = rt.logits_store.data();
    rt.h_row_logits_    = rt.row_store.data();
    rt.comm_.vote_bool  = [](bool local, bool* all, uint32_t, bool) { *all = local; return true; };
    rt.comm_.check_fault = [] { return true; };
    rt.comm_.allreduce_argmax = [&rt, world](DistributedArgmaxCandidate* cands, int M, uint32_t) {
        for (int i = 0; i < M; ++i) {
            uint64_t h = 0ULL;
            std::memcpy(&h, rt.d_masked_->x_norm[i], sizeof(h));
            const uint32_t words = ds41::grammar::vocab_words(kVocabSize);
            const uint32_t* mask = rt.d_masked_->in.active[i] ? (rt.d_masked_->in.masks + static_cast<size_t>(i) * words) : nullptr;
            const ds41::SampleParams sp{rt.d_masked_->in.seeds[i], rt.d_masked_->in.temps[i], 1.0f, 0};
            for (int r = 1; r < world; ++r) {
                const auto cut = small_range(r, world);
                std::vector<float> local(static_cast<size_t>(cut.size()));
                for (int64_t v = 0; v < cut.size(); ++v) {
                    local[static_cast<size_t>(v)] = logit_of(h, static_cast<int32_t>(cut.first + v));
                }
                const auto res = ds41::grammar::sample_masked_shard_exact(
                    local.data(), static_cast<int32_t>(cut.size()), static_cast<int32_t>(cut.first),
                    rt.d_masked_->in.pos[i], sp, mask, words);
                if (res.score > cands[i].score || (res.score == cands[i].score && res.token_id < cands[i].token_id)) {
                    cands[i].score    = res.score;
                    cands[i].token_id = res.token_id;
                }
            }
        }
        return true;
    };
    rt.comm_.allgather_bytes = [&rt, world](const void*, void* all, size_t bytes, cudaStream_t, uint32_t) {
        const size_t floats_per_rank = bytes / sizeof(float);
        const int max_cut = static_cast<int>(small_range(0, world).size());
        const int n = static_cast<int>(floats_per_rank / static_cast<size_t>(max_cut));
        float* dst = static_cast<float*>(all);
        for (int r = 1; r < world; ++r) {
            const auto cut = small_range(r, world);
            float* rdst = dst + static_cast<size_t>(r) * floats_per_rank;
            for (int i = 0; i < n; ++i) {
                uint64_t h = 0ULL;
                std::memcpy(&h, rt.d_masked_->x_norm[i], sizeof(h));
                for (int64_t v = 0; v < cut.size(); ++v) {
                    rdst[static_cast<size_t>(i) * static_cast<size_t>(cut.size()) + static_cast<size_t>(v)] =
                        logit_of(h, static_cast<int32_t>(cut.first + v));
                }
            }
        }
        return true;
    };
}

// Exact K = 0 single-step filtered draw for one prefix (reference oracle).
struct OracleDraw {
    int32_t token = 0;
    double  score = 0.0;
    bool    faulted = false;
};

OracleDraw exact_oracle_draw(const std::vector<int32_t>& seq, uint64_t salt,
                             const ds41::SampleParams& sp, const ds41::TokenFilter& f) {
    const uint64_t h = state_of(seq, salt);
    const uint64_t pos = static_cast<uint64_t>(seq.size() - 1u);
    std::vector<float> logits(static_cast<size_t>(kVocabSize));
    for (int32_t v = 0; v < kVocabSize; ++v) logits[static_cast<size_t>(v)] = logit_of(h, v);
    if (sp.temperature <= 0.0f) {
        const auto d = ds41::grammar::sample_masked_token_exact(
            logits.data(), kVocabSize, pos, sp, nullptr, 0u);
        return {d.token_id, d.score, d.faulted};
    }
    std::vector<ds41::RankedToken> kept;
    const ds41::TokenRace race{sp.seed, pos, 1.0 / static_cast<double>(sp.temperature)};
    if (!f.on()) {
        const auto d = ds41::grammar::sample_masked_token_exact(
            logits.data(), kVocabSize, pos, sp, nullptr, 0u);
        return {d.token_id, d.score, d.faulted};
    }
    const auto d = ds41::draw_filtered(logits.data(), kVocabSize, nullptr, race, f, {}, kept);
    return {d.token, d.bad ? ds41::numeric_guard::fault_score() : d.score, d.bad};
}

// Simulate GPU forward pass over `row_states` (unfiltered Gumbel-Max + optional pass lists).
void simulate_forward_pass(Ds41Tp4Runtime& rt,
                           const std::vector<uint64_t>& row_states,
                           const std::vector<int32_t>& row_positions,
                           const std::vector<ds41::SampleParams>& row_sps,
                           std::vector<TokenSampleOutput>& out_sampled) {
    const int M = static_cast<int>(row_states.size());
    const int world = rt.weights_->world_size();
    rt.dspark_last_batch_m_ = M;
    rt.batch_hidden.assign(static_cast<size_t>(M) * static_cast<size_t>(kHiddenSize), 0u);
    rt.d_batch_last_hidden_ = rt.batch_hidden.data();
    rt.lists.assign(static_cast<size_t>(std::min(M, ds41::token_list::kMaxRows)) * static_cast<size_t>(world),
                    ds41::token_list::List{});
    out_sampled.resize(static_cast<size_t>(M));
    std::vector<float> logits(static_cast<size_t>(kVocabSize));

    for (int m = 0; m < M; ++m) {
        std::memcpy(rt.batch_hidden.data() + static_cast<size_t>(m) * static_cast<size_t>(kHiddenSize),
                    &row_states[static_cast<size_t>(m)], sizeof(uint64_t));
        for (int32_t v = 0; v < kVocabSize; ++v) logits[static_cast<size_t>(v)] = logit_of(row_states[static_cast<size_t>(m)], v);
        const ds41::SampleParams sp_unfilt{row_sps[static_cast<size_t>(m)].seed,
                                           row_sps[static_cast<size_t>(m)].temperature, 1.0f, 0};
        const auto d = ds41::grammar::sample_masked_token_exact(
            logits.data(), kVocabSize, static_cast<uint64_t>(row_positions[static_cast<size_t>(m)]),
            sp_unfilt, nullptr, 0u, world);
        out_sampled[static_cast<size_t>(m)] = {d.token_id, d.score};

        if (m < ds41::token_list::kMaxRows && ds41::token_list::wanted(row_sps[static_cast<size_t>(m)]) && !d.faulted) {
            const ds41::TokenRace race{sp_unfilt.seed, static_cast<uint64_t>(row_positions[static_cast<size_t>(m)]),
                                       1.0 / static_cast<double>(sp_unfilt.temperature)};
            const ds41::FilteredDraw win{d.token_id, d.score, false};
            for (int r = 0; r < world; ++r) {
                const auto cut = small_range(r, world);
                rt.lists[static_cast<size_t>(m) * static_cast<size_t>(world) + static_cast<size_t>(r)] =
                    token_list_model::make(logits.data(), static_cast<int>(cut.first), static_cast<int>(cut.last),
                                           race, win, /*loose=*/0.02, /*poor=*/(r == 1));
            }
        }
    }
}

// Pick top-N tokens by logit + slight draft perturbation (simulating a realistic drafter that
// often agrees with primary, often hits fork alt1/alt2, and sometimes misses).
void draft_candidates(const std::vector<int32_t>& seq, uint64_t salt, uint64_t seed, float temp,
                      std::mt19937_64& rng, int32_t& out_prim, int32_t& out_alt1, int32_t& out_alt2) {
    const uint64_t h = state_of(seq, salt);
    const uint64_t pos = static_cast<uint64_t>(seq.size() - 1u);
    std::vector<std::pair<double, int32_t>> scored;
    scored.reserve(static_cast<size_t>(kVocabSize));
    const bool greedy = temp <= 0.0f;
    const double inv_t = greedy ? 1.0 : (1.0 / static_cast<double>(temp));
    for (int32_t v = 0; v < kVocabSize; ++v) {
        const float z = logit_of(h, v);
        // Add small draft noise so draft != exact target, creating realistic primary hits AND fork hits.
        const double noise = (static_cast<int>((rng() % 5u)) - 2) * 0.45;
        const double s = greedy
            ? (static_cast<double>(z) + noise)
            : (static_cast<double>(z) * inv_t + noise + ds41::Philox4x32::gumbel_f64(seed, pos, static_cast<uint32_t>(v)));
        scored.push_back({s, v});
    }
    std::partial_sort(scored.begin(), scored.begin() + 3, scored.end(),
                      [](const auto& a, const auto& b) { return a.first > b.first || (a.first == b.first && a.second < b.second); });
    out_prim = scored[0].second;
    out_alt1 = scored[1].second;
    out_alt2 = scored[2].second;
}

// ============================================================================
// Test 1: Multi-step bit-exact equivalence (K = 0 vs K = 5..32 with Forks,
//         Y-Tree, UnionTree, EditCopy, WPR-v2, Pass-Lists, W = 1..4)
// ============================================================================
void test_multistep_bit_exact() {
    struct Config {
        const char* name;
        float temp;
        float top_p;
        int32_t top_k;
        float min_p;
        bool expect_filter_on;
    };
    const Config configs[] = {
        {"T=1.0 top_p=0.95",                1.0f, 0.95f,  0, 0.00f, true},
        {"T=1.0 top_k=40",                  1.0f, 1.00f, 40, 0.00f, true},
        {"T=1.0 min_p=0.05",                1.0f, 1.00f,  0, 0.05f, true},
        {"T=1.0 top_p=0.95 top_k=40 min_p=0.05", 1.0f, 0.95f, 40, 0.05f, true},
        {"T=0.7 top_p=0.90 min_p=0.05",     0.7f, 0.90f,  0, 0.05f, true},
        {"T=0.0 greedy + top_p=0.95",       0.0f, 0.95f, 40, 0.05f, false},
        {"T=1.0 unfiltered control",        1.0f, 1.00f,  0, 0.00f, false},
    };

    long total_tokens = 0;
    long total_fork_hits = 0;
    long total_ytree_cont_hits = 0;
    long total_union_hits = 0;
    long total_editcopy_hits = 0;
    long total_wpr_promos = 0;
    long total_pass_list_fork_settles = 0;
    long neg_control_mismatches = 0;

    std::mt19937_64 rng(20261230ULL);

    for (const Config& cfg : configs) {
        for (int world : {1, 2, 4}) {
            for (bool pass_lists : {true, false}) {
                for (bool short_list : {true, false}) {
                    Ds41Tp4Runtime rt;
                    setup_runtime_for_world(rt, world);
                    ds41_engine_t engine(rt);
                    engine.pass_lists = pass_lists;
                    engine.decode_scratch.filter_redraw.short_list = short_list;
                    engine.decode_scratch.filter_redraw.reserve(kVocabSize, 192u);
                    engine.decode_scratch.grammar_redraw.reserve(kVocabSize, 8u, 192u);

                    const uint64_t seed = rng();
                    const uint64_t salt = rng();
                    const int max_tokens = 48;

                    // Admit request via exact shipped take_filter()
                    ds41::SampleParams sp_in{seed, cfg.temp, cfg.top_p, cfg.top_k, cfg.min_p};
                    ds41::TokenFilter tf = ds41::take_filter(sp_in, kVocabSize);
                    REQUIRE(tf.on() == cfg.expect_filter_on);
                    REQUIRE(sp_in.top_p == 1.0f && sp_in.top_k == 0 && sp_in.min_p == 0.0f);

                    // Verify DSpark filter-aware top_p plumbing
                    ds41::gumbel_top8::Top8SwitchConfig sw_cfg{};
                    const float draft_top_p = tf.on() ? tf.top_p : sp_in.top_p;
                    const auto& sw = sw_cfg.select_for_top_p(draft_top_p);
                    if (tf.on() && cfg.top_p < 1.0f) {
                        REQUIRE(sw.a == sw_cfg.top_p_lt1.a && sw.dmax == sw_cfg.top_p_lt1.dmax);
                    } else {
                        REQUIRE(sw.a == sw_cfg.top_p_eq1.a && sw.dmax == sw_cfg.top_p_eq1.dmax);
                    }

                    // Verify PLD/EditCopy sampler gate passes for filtered Gumbel BINV=1 requests
                    REQUIRE(ds41::c1::is_pld_sampler_eligible(
                        /*binv=*/true, ds41::bverify::SpecVerifyPolicy::Gumbel,
                        /*pld_stoch=*/true, sp_in.temperature, sp_in.top_p, sp_in.top_k));

                    // Build K = 0 exact oracle sequence of length `max_tokens`
                    std::vector<int32_t> prompt = {11, 29, 43, 7};
                    std::vector<int32_t> oracle_seq = prompt;
                    std::vector<OracleDraw> oracle_draws;
                    for (int t = 0; t < max_tokens; ++t) {
                        const auto d = exact_oracle_draw(oracle_seq, salt, sp_in, tf);
                        REQUIRE(!d.faulted);
                        oracle_draws.push_back(d);
                        oracle_seq.push_back(d.token);
                        if (d.token == kEos) break;
                    }

                    // Now run speculative multi-step decoding with rotating topologies:
                    //   step % 4 == 0: F=3 Topology 2A+2B + Y-tree flen=3
                    //   step % 4 == 1: UnionTree flen=8 on fork 0 + WPR-v2
                    //   step % 4 == 2: EditCopy long linear chain (K=20, and occasionally K=68 > kMaxRows=64!)
                    //   step % 4 == 3: F=4 multi-depth forks + Y-tree flen=2
                    ActiveReq req{};
                    req.params.seed        = seed;
                    req.params.temperature = sp_in.temperature;
                    req.params.top_p       = sp_in.top_p;
                    req.params.top_k       = sp_in.top_k;
                    req.params.max_tokens  = max_tokens;
                    req.slot_id            = 0;
                    req.prompt             = prompt;
                    req.next_pos           = static_cast<int32_t>(prompt.size()) - 1;
                    req.generated          = 0;
                    req.filter             = tf;
                    engine.reqs[100u]      = std::move(req);

                    std::vector<int32_t> spec_seq = prompt;
                    std::vector<OracleDraw> spec_draws;
                    g_count = {};

                    int step = 0;
                    while (true) {
                        auto& r = engine.reqs.at(100u);
                        const int rem = r.params.max_tokens - r.generated;
                        if (rem <= 0) break;
                        const int mode = step % 4;
                        int K = (mode == 2) ? ((step == 2 && world == 4) ? 68 : 18) : 5;
                        K = std::min(K, std::max(0, rem - 1));

                        // Build primary drafts + fork alternatives
                        std::vector<int32_t> prim_drafts(static_cast<size_t>(K));
                        std::vector<int32_t> sib1(static_cast<size_t>(K), -1);
                        std::vector<int32_t> sib2(static_cast<size_t>(K), -1);
                        double p1[8]{}, p2[8]{}, p3[8]{};
                        std::vector<int32_t> cur = spec_seq;
                        for (int j = 0; j < K; ++j) {
                            int32_t d0 = 0, a1 = 0, a2 = 0;
                            draft_candidates(cur, salt, seed, r.params.temperature, rng, d0, a1, a2);
                            // On EditCopy step, bias early tokens toward oracle so long linear chains accept
                            if (mode == 2 && j < 6 && (rng() % 3u != 0u)) {
                                d0 = exact_oracle_draw(cur, salt, sp_in, tf).token;
                                if (a1 == d0) a1 = (d0 + 1) % kVocabSize;
                            }
                            prim_drafts[static_cast<size_t>(j)] = d0;
                            sib1[static_cast<size_t>(j)] = a1;
                            sib2[static_cast<size_t>(j)] = a2;
                            if (j < 8) { p1[j] = 0.55; p2[j] = 0.25; p3[j] = 0.12; }
                            cur.push_back(d0);
                        }

                        // Exercise WPR-v2 promotion with filtered (wpr_top_p, wpr_top_k)
                        const float wpr_top_p = r.filter.on() ? r.filter.top_p : r.params.top_p;
                        const int32_t wpr_top_k = r.filter.on() ? r.filter.top_k : r.params.top_k;
                        if (mode != 2 && K > 0 && !r.grammar.checks(r.generated)) {
                            const int k_wpr = std::min(K, 8);
                            const int upd = ds41::p23b::apply_wpr_v2_multi_depth(
                                r.wpr_state, r.next_pos, k_wpr, r.params.seed, r.params.temperature,
                                wpr_top_p, wpr_top_k, prim_drafts.data(), sib1.data(), sib2.data(),
                                p1, p2, p3, /*is_gumbel_posterior=*/true, /*allow_f2=*/true);
                            total_wpr_promos += upd;
                            r.wpr_state.clear();
                        }

                        // Build forks for non-EditCopy steps when K >= 2
                        int32_t fork_active = 0;
                        int32_t fork_slots[4] = {-1, -1, -1, -1};
                        int32_t fork_depths[4] = {-1, -1, -1, -1};
                        int32_t fork_alts[4] = {-1, -1, -1, -1};
                        int32_t fork_lens[4] = {1, 1, 1, 1};
                        int32_t fork_sib_rows[4] = {-1, -1, -1, -1};
                        std::vector<int32_t> fork0_cont;

                        auto add_fork = [&](int32_t d, int32_t alt, int32_t flen) {
                            if (fork_active >= 4 || d < 0 || d >= K || alt < 0 || alt == prim_drafts[static_cast<size_t>(d)]) return;
                            for (int f = 0; f < fork_active; ++f) {
                                if (fork_depths[f] == d && fork_alts[f] == alt) return;
                            }
                            fork_slots[fork_active]  = 1 + fork_active;
                            fork_depths[fork_active] = d;
                            fork_alts[fork_active]   = alt;
                            fork_lens[fork_active]   = flen;
                            ++fork_active;
                        };

                        if (mode != 2 && K >= 2) {
                            // Inject oracle token into fork alt on ~40% of steps when primary rejects so forks hit heavily!
                            const auto o0 = exact_oracle_draw(spec_seq, salt, sp_in, tf);
                            const int32_t alt0 = (o0.token != prim_drafts[0] && (rng() % 5u) < 3u) ? o0.token : sib1[0];
                            const int32_t flen0 = (mode == 1) ? std::min(8, std::max(1, rem - 1))
                                                : (mode == 0) ? 3 : 2;
                            add_fork(0, alt0, flen0);
                            if (mode == 0) {
                                // Topology 2B (width-3 at depth 0) + depth 1
                                add_fork(0, sib2[0], 1);
                                add_fork(1, sib1[1], 1);
                            } else if (mode == 3) {
                                add_fork(0, sib2[0], 1);
                                add_fork(1, sib1[1], 1);
                                if (K >= 3) add_fork(2, sib1[2], 1);
                            } else {
                                add_fork(1, sib1[1], 1);
                            }

                            if (fork_active > 0 && fork_lens[0] > 1) {
                                std::vector<int32_t> fseq = spec_seq;
                                for (int j = 0; j < fork_depths[0]; ++j) fseq.push_back(prim_drafts[static_cast<size_t>(j)]);
                                fseq.push_back(fork_alts[0]);
                                for (int c = 0; c < fork_lens[0] - 1; ++c) {
                                    int32_t c0 = 0, ca1 = 0, ca2 = 0;
                                    draft_candidates(fseq, salt, seed, r.params.temperature, rng, c0, ca1, ca2);
                                    if (rng() % 2u == 0u) c0 = exact_oracle_draw(fseq, salt, sp_in, tf).token;
                                    fork0_cont.push_back(c0);
                                    fseq.push_back(c0);
                                }
                            }
                        }

                        // Assemble target pass rows (exact match to 12_step_tp4.cuh!)
                        const ds41::SampleParams sp_row = row_params(&engine, r, r.params.seed);
                        if (!r.filter.on()) {
                            REQUIRE(sp_row.top_k == 0);
                        } else if (pass_lists) {
                            REQUIRE(sp_row.top_k == ds41::token_list::kWanted);
                        }

                        std::vector<uint64_t> row_states;
                        std::vector<int32_t>  v_tokens;
                        std::vector<int32_t>  v_positions;
                        std::vector<ds41::SampleParams> v_sps;

                        std::vector<int32_t> pseq = spec_seq;
                        row_states.push_back(state_of(pseq, salt));
                        v_tokens.push_back(pseq.back());
                        v_positions.push_back(r.next_pos);
                        v_sps.push_back(sp_row);
                        for (int j = 0; j < K; ++j) {
                            pseq.push_back(prim_drafts[static_cast<size_t>(j)]);
                            row_states.push_back(state_of(pseq, salt));
                            v_tokens.push_back(prim_drafts[static_cast<size_t>(j)]);
                            v_positions.push_back(r.next_pos + 1 + j);
                            v_sps.push_back(sp_row);
                        }

                        for (int fi = 0; fi < fork_active; ++fi) {
                            fork_sib_rows[fi] = static_cast<int32_t>(v_tokens.size());
                            const int flen = (fi == 0) ? fork_lens[0] : 1;
                            std::vector<int32_t> fseq = spec_seq;
                            for (int j = 0; j < fork_depths[fi]; ++j) fseq.push_back(prim_drafts[static_cast<size_t>(j)]);
                            for (int fj = 0; fj < flen; ++fj) {
                                const int32_t ftok = (fj == 0) ? fork_alts[fi] : fork0_cont[static_cast<size_t>(fj - 1)];
                                fseq.push_back(ftok);
                                row_states.push_back(state_of(fseq, salt));
                                v_tokens.push_back(ftok);
                                v_positions.push_back(r.next_pos + fork_depths[fi] + 1 + fj);
                                v_sps.push_back(sp_row); // exact shipped row_params() on fork rows!
                            }
                        }

                        std::vector<TokenSampleOutput> sampled;
                        simulate_forward_pass(rt, row_states, v_positions, v_sps, sampled);
                        const std::vector<TokenSampleOutput> pre_stage2 = sampled;

                        // Stage 1: exact shipped check_tokens_locked() on primary chain
                        const int32_t prim_rows = K + 1;
                        if (r.checks_tokens()) {
                            clear_checked_paths(&engine);
                            add_checked_path(&engine, 100u, r, r.params.seed, /*batch_row=*/0, r.next_pos,
                                             sampled.data(), std::min(prim_rows, rem),
                                             K > 0 ? v_tokens.data() + 1 : nullptr);
                            REQUIRE(check_tokens_locked(&engine));
                        }

                        // Snapshot post-Stage-1 (before Stage-2 fork settle) for negative control!
                        const std::vector<TokenSampleOutput> post_stage1 = sampled;

                        // Stage 2: exact shipped check_winning_fork_locked()!
                        bool fork_checked = false;
                        REQUIRE(check_winning_fork_locked(
                            &engine, 100u, r.next_pos, /*primary_batch_offset=*/0, K, prim_rows,
                            r.params.seed, v_tokens.data(), v_tokens.size(),
                            fork_active, fork_slots, fork_depths, fork_alts, fork_lens, fork_sib_rows,
                            sampled.data(), sampled.size(), &fork_checked));
                        if (!r.filter.on()) {
                            REQUIRE(!fork_checked);
                        }
                        if (fork_checked && pass_lists) {
                            total_pass_list_fork_settles += engine.decode_scratch.filter_redraw.from_pass;
                        }

                        // Walk acceptance exactly as in 12_step_tp4.cuh!
                        const auto walked = ds41::cold_shield::walk(K, prim_rows, [&](int32_t j) {
                            return sampled[static_cast<size_t>(j)].token_id == prim_drafts[static_cast<size_t>(j)];
                        });
                        const int a = walked.accepted;
                        std::vector<TokenSampleOutput> step_emit;
                        for (int j = 0; j <= a; ++j) step_emit.push_back(sampled[static_cast<size_t>(j)]);

                        bool took_sib = false;
                        int hit_fi = -1;
                        if (fork_active > 0) {
                            for (int fi = 0; fi < fork_active; ++fi) {
                                if (a == fork_depths[fi] && step_emit[static_cast<size_t>(a)].token_id == fork_alts[fi]) {
                                    const int flen = (fi == 0) ? fork_lens[0] : 1;
                                    took_sib = true;
                                    hit_fi = fi;
                                    // Verify negative control: did unfiltered fork draw differ from settled?
                                    if (r.filter.on() &&
                                        post_stage1[static_cast<size_t>(fork_sib_rows[fi])].token_id !=
                                        sampled[static_cast<size_t>(fork_sib_rows[fi])].token_id) {
                                        ++neg_control_mismatches;
                                    }
                                    for (int fj = 0; fj < flen; ++fj) {
                                        const auto& s_f = sampled[static_cast<size_t>(fork_sib_rows[fi] + fj)];
                                        step_emit.push_back(s_f);
                                        if (fj + 1 >= flen) break;
                                        if (s_f.token_id != fork0_cont[static_cast<size_t>(fj)]) break;
                                    }
                                    break;
                                }
                            }
                        }

                        // Verify non-winning fork rows were NEVER touched by Stage 2!
                        for (int fi = 0; fi < fork_active; ++fi) {
                            if (fi == hit_fi) continue;
                            const int flen = (fi == 0) ? fork_lens[0] : 1;
                            for (int fj = 0; fj < flen; ++fj) {
                                const size_t idx = static_cast<size_t>(fork_sib_rows[fi] + fj);
                                REQUIRE(sampled[idx].token_id == pre_stage2[idx].token_id);
                                REQUIRE(std::memcmp(&sampled[idx].best_score, &pre_stage2[idx].best_score, sizeof(double)) == 0);
                            }
                        }

                        // Commit tokens (respecting EOS & max_tokens) and assert bit-exact oracle match!
                        int emitted = 0;
                        bool req_done = false;
                        for (size_t j = 0; j < step_emit.size(); ++j) {
                            const auto& s = step_emit[j];
                            const size_t t_idx = spec_draws.size();
                            REQUIRE(t_idx < oracle_draws.size());
                            REQUIRE(s.token_id == oracle_draws[t_idx].token);
                            REQUIRE(std::memcmp(&s.best_score, &oracle_draws[t_idx].score, sizeof(double)) == 0);
                            spec_draws.push_back({s.token_id, s.best_score, false});
                            spec_seq.push_back(s.token_id);
                            r.generated++;
                            emitted++;
                            total_tokens++;
                            if (s.token_id == kEos || r.generated >= r.params.max_tokens) {
                                req_done = true;
                                break;
                            }
                        }
                        if (mode == 2 && a > 0) total_editcopy_hits += a;
                        if (took_sib && emitted > a + 1) {
                            ++total_fork_hits;
                            if (mode == 0 && emitted > a + 2) ++total_ytree_cont_hits;
                            if (mode == 1 && emitted > a + 2) ++total_union_hits;
                        }

                        // Record WPR-v2 stale rows exactly as in 12_step_tp4.cuh
                        r.wpr_state.clear();
                        if (!r.grammar.checks(r.generated) && !took_sib && !req_done && K > 0 && a < K) {
                            int32_t stale_toks[ds41::gumbel_top8::kWprV2MaxEntries];
                            int32_t stale_n = 0;
                            const int max_d = std::min<int>(ds41::gumbel_top8::kWprV2MaxEntries, K - a);
                            for (int d = 0; d < max_d; ++d) {
                                const int srow = a + 1 + d;
                                if (!sampled[static_cast<size_t>(srow)].faulted()) {
                                    stale_toks[stale_n++] = sampled[static_cast<size_t>(srow)].token_id;
                                } else {
                                    break;
                                }
                            }
                            if (stale_n > 0) {
                                r.wpr_state.record_multi(
                                    stale_toks, nullptr, stale_n, r.next_pos + a + 1,
                                    r.params.seed, r.params.temperature, wpr_top_p, wpr_top_k);
                            }
                        }

                        r.next_pos += emitted;
                        ++step;
                        if (req_done) break;
                    }

                    REQUIRE(spec_draws.size() == oracle_draws.size());
                    if (!cfg.expect_filter_on) {
                        REQUIRE(g_count.commands == 0 && g_count.command_rows == 0 && g_count.launches == 0);
                    }
                }
            }
        }
    }

    REQUIRE(total_tokens > 3000);
    REQUIRE(total_fork_hits > 100);
    REQUIRE(total_ytree_cont_hits > 10);
    REQUIRE(total_union_hits > 10);
    REQUIRE(total_editcopy_hits > 50);
    REQUIRE(total_pass_list_fork_settles > 50);
    REQUIRE(neg_control_mismatches > 10);
    std::printf("[PASS] test_multistep_bit_exact: %ld bit-exact tokens (0-ULP vs K=0), %ld fork hits, "
                "%ld Y-tree cont hits, %ld UnionTree hits, %ld EditCopy hits, %ld WPR-v2 promos, "
                "%ld pass-list fork settles, %ld negative-control divergences caught\n",
                total_tokens, total_fork_hits, total_ytree_cont_hits, total_union_hits,
                total_editcopy_hits, total_wpr_promos, total_pass_list_fork_settles, neg_control_mismatches);
}

// ============================================================================
// Test 2: Statistical TVD = 0.0 Chi-Square Proof on Active Filtered Forks
//         + Negative Control (skipping Stage-2 fork settle -> |z| >> 10!)
// ============================================================================
void test_tvd_zero_chi_square() {
    struct Case {
        const char* name;
        ds41::TokenFilter f;
    };
    const Case cases[] = {
        {"top_p=0.95", {0.95f, 0, 0.0f}},
        {"top_k=40",   {1.00f, 40, 0.0f}},
        {"min_p=0.05", {1.00f, 0, 0.05f}},
    };

    constexpr long kDraws = 100000;
    const uint64_t h_fork = 0x123456789ABCDEF1ULL;
    std::vector<float> logits(static_cast<size_t>(kVocabSize));
    for (int32_t v = 0; v < kVocabSize; ++v) logits[static_cast<size_t>(v)] = logit_of(h_fork, v);

    Ds41Tp4Runtime rt;
    setup_runtime_for_world(rt, 4);
    ds41_engine_t engine(rt);
    engine.pass_lists = true;
    engine.decode_scratch.filter_redraw.short_list = true;
    engine.decode_scratch.filter_redraw.reserve(kVocabSize, 16u);

    for (const Case& c : cases) {
        // Compute exact target filtered probabilities over kept support
        std::vector<ds41::RankedToken> kept;
        for (int32_t v = 0; v < kVocabSize; ++v) kept.push_back({logits[static_cast<size_t>(v)], v, 0u});
        ds41::filter_tokens(kept, {0u, 0u, 1.0}, c.f);
        std::vector<double> prob(static_cast<size_t>(kVocabSize), 0.0);
        double zsum = 0.0;
        for (const auto& t : kept) {
            prob[static_cast<size_t>(t.id)] = std::exp(static_cast<double>(t.logit));
            zsum += prob[static_cast<size_t>(t.id)];
        }
        for (double& p : prob) p /= zsum;

        // Run kDraws simulated fork-hit steps through the exact shipped check_winning_fork_locked()
        // and simultaneously track the negative control (skipping Stage-2 settlement!).
        std::vector<long> counts_good(static_cast<size_t>(kVocabSize), 0);
        std::vector<long> counts_buggy(static_cast<size_t>(kVocabSize), 0);

        ActiveReq req{};
        req.params.seed        = 0xCAFEBABE2026ULL;
        req.params.temperature = 1.0f;
        req.params.top_p       = 1.0f;
        req.params.top_k       = 0;
        req.params.max_tokens  = 100;
        req.slot_id            = 0;
        req.filter             = c.f;
        engine.reqs[200u]      = std::move(req);

        const int32_t prim_draft = 7;
        const int32_t fork_alt   = 13;
        const int32_t v_tokens[3] = {5, prim_draft, fork_alt};
        const int32_t fork_slots[1] = {1};
        const int32_t fork_depths[1] = {0};
        const int32_t fork_alts[1] = {fork_alt};
        const int32_t fork_lens[1] = {1};
        const int32_t fork_sib_rows[1] = {2};

        rt.dspark_last_batch_m_ = 3;
        rt.batch_hidden.assign(3u * static_cast<size_t>(kHiddenSize), 0u);
        std::memcpy(rt.batch_hidden.data() + 2u * static_cast<size_t>(kHiddenSize), &h_fork, sizeof(uint64_t));
        rt.d_batch_last_hidden_ = rt.batch_hidden.data();
        rt.lists.assign(3u * 4u, ds41::token_list::List{});

        for (long i = 0; i < kDraws; ++i) {
            const int32_t base_pos = static_cast<int32_t>(i * 2);
            const uint64_t fork_pos = static_cast<uint64_t>(base_pos + 1);
            const ds41::SampleParams sp_unfilt{0xCAFEBABE2026ULL, 1.0f, 1.0f, 0};
            const auto raw = ds41::grammar::sample_masked_token_exact(
                logits.data(), kVocabSize, fork_pos, sp_unfilt, nullptr, 0u, 4);
            ++counts_buggy[static_cast<size_t>(raw.token_id)];

            // Populate pass lists on fork row 2
            const ds41::TokenRace race{sp_unfilt.seed, fork_pos, 1.0};
            const ds41::FilteredDraw win{raw.token_id, raw.score, false};
            for (int r = 0; r < 4; ++r) {
                const auto cut = small_range(r, 4);
                rt.lists[2u * 4u + static_cast<size_t>(r)] =
                    token_list_model::make(logits.data(), static_cast<int>(cut.first), static_cast<int>(cut.last), race, win);
            }

            TokenSampleOutput sampled[3] = {
                {fork_alt, 1.0}, // settled primary rejection matching fork_alt!
                {0, 0.0},        // unused stale primary row
                {raw.token_id, raw.score}, // unfiltered fork row
            };
            bool fork_checked = false;
            REQUIRE(check_winning_fork_locked(
                &engine, 200u, base_pos, 0, /*K=*/1, /*slot_live=*/2,
                0xCAFEBABE2026ULL, v_tokens, 3u,
                1, fork_slots, fork_depths, fork_alts, fork_lens, fork_sib_rows,
                sampled, 3u, &fork_checked));
            REQUIRE(fork_checked);
            ++counts_good[static_cast<size_t>(sampled[2].token_id)];
        }

        auto eval_chi = [&](const std::vector<long>& cnt) -> std::pair<double, long> {
            double chi = 0.0, rest_p = 0.0, rest_n = 0.0;
            int cells = 0;
            long outside = 0;
            for (int v = 0; v < kVocabSize; ++v) {
                const double want = prob[static_cast<size_t>(v)] * static_cast<double>(kDraws);
                if (want == 0.0) { outside += cnt[static_cast<size_t>(v)]; continue; }
                if (want < 10.0) { rest_p += want; rest_n += static_cast<double>(cnt[static_cast<size_t>(v)]); continue; }
                const double diff = static_cast<double>(cnt[static_cast<size_t>(v)]) - want;
                chi += (diff * diff) / want;
                ++cells;
            }
            if (rest_p >= 10.0) {
                const double diff = rest_n - rest_p;
                chi += (diff * diff) / rest_p;
                ++cells;
            }
            const double k = std::max(1, cells - 1);
            const double cc = 2.0 / (9.0 * k);
            return {(std::cbrt(chi / k) - (1.0 - cc)) / std::sqrt(cc), outside};
        };

        const auto good  = eval_chi(counts_good);
        const auto buggy = eval_chi(counts_buggy);
        std::printf("[PASS] TVD=0 chi-square %-10s (fork hits=%ld): z=%5.2f outside=%ld | no-stage2 neg-ctrl: outside=%ld\n",
                    c.name, kDraws, good.first, good.second, buggy.second);
        REQUIRE(std::fabs(good.first) < 4.0 && good.second == 0);
        REQUIRE(buggy.second > 500); // Proves skipping Stage-2 emits hundreds of illegal out-of-support tokens!
    }
}

// ============================================================================
// Test 3: Adversarial Edge Cases (cold_shield, EOS, max_tokens, free grammar
//         tokens + last_token disarm, active grammar isolation, faults)
// ============================================================================
void test_adversarial_edge_cases() {
    Ds41Tp4Runtime rt;
    setup_runtime_for_world(rt, 4);
    ds41_engine_t engine(rt);
    engine.pass_lists = false; // Force exact gather path to also verify gather counts & failure propagation!
    engine.decode_scratch.filter_redraw.short_list = true;
    engine.decode_scratch.filter_redraw.reserve(kVocabSize, 32u);

    const uint64_t seed = 0x9988776655443322ULL;
    const ds41::TokenFilter f95{0.95f, 0, 0.0f};
    const uint64_t h_f0 = 0x1111222233334444ULL;
    const uint64_t h_f1 = 0x5555666677778888ULL;

    auto find_changed_pos = [&](uint64_t h, int32_t& out_raw, OracleDraw& out_exact) -> int32_t {
        std::vector<float> logits(static_cast<size_t>(kVocabSize));
        for (int32_t v = 0; v < kVocabSize; ++v) logits[static_cast<size_t>(v)] = logit_of(h, v);
        std::vector<ds41::RankedToken> kept;
        for (int32_t p = 10; p < 5000; ++p) {
            const auto raw = ds41::grammar::sample_masked_token_exact(
                logits.data(), kVocabSize, static_cast<uint64_t>(p), {seed, 1.0f, 1.0f, 0}, nullptr, 0u, 4);
            const auto ex = ds41::draw_filtered(logits.data(), kVocabSize, nullptr, {seed, static_cast<uint64_t>(p), 1.0}, f95, {}, kept);
            if (raw.token_id != ex.token) {
                out_raw = raw.token_id;
                out_exact = {ex.token, ex.score, ex.bad};
                return p;
            }
        }
        REQUIRE(false && "failed to find position where top_p=0.95 changes winner");
        return -1;
    };

    int32_t raw_f0 = -1, raw_f1 = -1;
    OracleDraw ex_f0{}, ex_f1{};
    const int32_t pos_f0 = find_changed_pos(h_f0, raw_f0, ex_f0);
    const int32_t pos_f1 = find_changed_pos(h_f1, raw_f1, ex_f1);
    REQUIRE(raw_f0 != ex_f0.token && raw_f1 != ex_f1.token);

    // Prepare runtime hidden states for rows 0..7
    rt.dspark_last_batch_m_ = 8;
    rt.batch_hidden.assign(8u * static_cast<size_t>(kHiddenSize), 0u);
    std::memcpy(rt.batch_hidden.data() + 6u * static_cast<size_t>(kHiddenSize), &h_f0, sizeof(uint64_t));
    std::memcpy(rt.batch_hidden.data() + 7u * static_cast<size_t>(kHiddenSize), &h_f1, sizeof(uint64_t));
    rt.d_batch_last_hidden_ = rt.batch_hidden.data();

    // --- Case 3A: Cold-shield cut with slot_live == 2 and fork hit at a == 1 (slot_live - 1) ---
    {
        ActiveReq r{};
        r.params.seed = seed; r.params.temperature = 1.0f; r.params.top_p = 1.0f; r.params.top_k = 0;
        r.params.max_tokens = 100; r.slot_id = 0; r.generated = 0; r.filter = f95;
        engine.reqs[1u] = std::move(r);
        // Primary: K=5, slot_live=2 (rows 0,1 live; rows 2..5 cut by cold shield).
        // Row 0 matches draft 10; row 1 rejects draft 20 with token 30 == fork_alt[0] at depth 1!
        const int32_t v_tokens[8] = {5, 10, 20, 21, 22, 23, 30, 99};
        const int32_t f_slots[1] = {1}, f_depths[1] = {1}, f_alts[1] = {30}, f_lens[1] = {1}, f_rows[1] = {6};
        TokenSampleOutput sampled[8]{};
        sampled[0] = {10, 1.0};
        sampled[1] = {30, 1.0}; // rejects d_1=20, matches fork_alt=30!
        sampled[6] = {raw_f0, 0.5};
        bool checked = false;
        // base_pos = pos_f0 - 2 so fork row at depth 1 has position base_pos + 1 + 1 == pos_f0!
        REQUIRE(check_winning_fork_locked(
            &engine, 1u, pos_f0 - 2, 0, /*K=*/5, /*slot_live=*/2,
            seed, v_tokens, 8u, 1, f_slots, f_depths, f_alts, f_lens, f_rows, sampled, 8u, &checked));
        REQUIRE(checked);
        REQUIRE(sampled[6].token_id == ex_f0.token);
        REQUIRE(std::memcmp(&sampled[6].best_score, &ex_f0.score, sizeof(double)) == 0);
    }

    // --- Case 3B: Cold-shield cut_hit == 1 (all live primary rows match) -> fork NOT touched ---
    {
        const int32_t v_tokens[8] = {5, 10, 20, 21, 22, 23, 30, 99};
        const int32_t f_slots[1] = {1}, f_depths[1] = {1}, f_alts[1] = {30}, f_lens[1] = {1}, f_rows[1] = {6};
        TokenSampleOutput sampled[8]{};
        sampled[0] = {10, 1.0};
        sampled[1] = {20, 1.0}; // matches d_1=20 -> cut_hit=1!
        sampled[6] = {raw_f0, 0.5};
        bool checked = false;
        REQUIRE(check_winning_fork_locked(
            &engine, 1u, pos_f0 - 2, 0, /*K=*/5, /*slot_live=*/2,
            seed, v_tokens, 8u, 1, f_slots, f_depths, f_alts, f_lens, f_rows, sampled, 8u, &checked));
        REQUIRE(!checked && sampled[6].token_id == raw_f0);
    }

    // --- Case 3C: EOS on primary rejection: ignore_eos=false skips fork, ignore_eos=true settles fork ---
    {
        const int32_t v_tokens[8] = {5, 10, 20, 21, 22, 23, kEos, 99};
        const int32_t f_slots[1] = {1}, f_depths[1] = {0}, f_alts[1] = {kEos}, f_lens[1] = {1}, f_rows[1] = {6};
        TokenSampleOutput sampled[8]{};
        sampled[0] = {kEos, 1.0};
        sampled[6] = {raw_f0, 0.5};
        bool checked = false;
        engine.reqs.at(1u).ignore_eos = false;
        REQUIRE(check_winning_fork_locked(
            &engine, 1u, pos_f0 - 1, 0, 5, 6, seed, v_tokens, 8u,
            1, f_slots, f_depths, f_alts, f_lens, f_rows, sampled, 8u, &checked));
        REQUIRE(!checked && sampled[6].token_id == raw_f0);

        engine.reqs.at(1u).ignore_eos = true;
        REQUIRE(check_winning_fork_locked(
            &engine, 1u, pos_f0 - 1, 0, 5, 6, seed, v_tokens, 8u,
            1, f_slots, f_depths, f_alts, f_lens, f_rows, sampled, 8u, &checked));
        REQUIRE(checked && sampled[6].token_id == ex_f0.token);
        engine.reqs.at(1u).ignore_eos = false;
    }

    // --- Case 3D: max_tokens truncation inside multi-row fork (flen=2, budget=2 -> only fj=0 settled) ---
    {
        engine.reqs.at(1u).generated = 98; // max_tokens=100 -> budget=2 (1 primary + 1 fork)
        const int32_t v_tokens[8] = {5, 10, 20, 21, 22, 23, 30, ex_f0.token};
        const int32_t f_slots[1] = {1}, f_depths[1] = {0}, f_alts[1] = {30}, f_lens[1] = {2}, f_rows[1] = {6};
        TokenSampleOutput sampled[8]{};
        sampled[0] = {30, 1.0};
        sampled[6] = {raw_f0, 0.5};
        sampled[7] = {raw_f1, 0.5};
        bool checked = false;
        REQUIRE(check_winning_fork_locked(
            &engine, 1u, pos_f0 - 1, 0, 5, 6, seed, v_tokens, 8u,
            1, f_slots, f_depths, f_alts, f_lens, f_rows, sampled, 8u, &checked));
        REQUIRE(checked);
        REQUIRE(sampled[6].token_id == ex_f0.token);
        REQUIRE(sampled[7].token_id == raw_f1); // untouched past max_tokens!
        engine.reqs.at(1u).generated = 0;
    }

    // --- Case 3E: Free leading grammar tokens (first_checked > generated) + last_token early disarm on fork row 0 ---
    {
        ds41_grammar_hooks_t hooks{};
        hooks.build_verify_masks = [](void*, const int32_t*, size_t, uint32_t, uint32_t*, uint8_t*) -> int32_t { return 0; };
        hooks.advance_committed  = [](void*, const int32_t*, size_t) -> int32_t { return 0; };

        // Subcase 3E-1: g_room <= a + 1 (first_checked=1, generated=0, a=0, y_0 != last_token) -> skip fork!
        ActiveReq rg{};
        rg.params.seed = seed; rg.params.temperature = 1.0f; rg.params.top_p = 1.0f; rg.params.top_k = 0;
        rg.params.max_tokens = 100; rg.slot_id = 0; rg.generated = 0; rg.filter = f95;
        REQUIRE(rg.grammar.install(&hooks, /*first_checked=*/1u, /*last_token=*/ex_f0.token));
        engine.reqs[2u] = std::move(rg);
        const int32_t v_tokens[8] = {5, 10, 20, 21, 22, 23, 30, ex_f0.token};
        const int32_t f_slots[1] = {1}, f_depths[1] = {0}, f_alts[1] = {30}, f_lens[1] = {2}, f_rows[1] = {6};
        TokenSampleOutput sampled[8]{};
        sampled[0] = {30, 1.0};
        sampled[6] = {raw_f0, 0.5};
        sampled[7] = {raw_f1, 0.5};
        bool checked = false;
        REQUIRE(check_winning_fork_locked(
            &engine, 2u, pos_f0 - 1, 0, 5, 6, seed, v_tokens, 8u,
            1, f_slots, f_depths, f_alts, f_lens, f_rows, sampled, 8u, &checked));
        REQUIRE(!checked && sampled[6].token_id == raw_f0);

        // Subcase 3E-2: g_room == 2 > a + 1 (first_checked=2, generated=0, a=0, last_token == ex_f0.token)
        // Fork row 0 settles to ex_f0.token == last_token AND matches cont draft ex_f0.token ->
        // AcceptedStep::cut sees last_token at index 1 < 2, lifts cut, and emits fork row 1 too!
        // Stage 2 MUST settle BOTH fork row 0 AND fork row 1!
        REQUIRE(engine.reqs.at(2u).grammar.install(&hooks, /*first_checked=*/2u, /*last_token=*/ex_f0.token));
        // Find a pair of consecutive positions where both rows change under top_p=0.95 (or use pos_f0 and pos_f0+1)
        const std::vector<float> l1 = [&] {
            std::vector<float> v(static_cast<size_t>(kVocabSize));
            for (int32_t i = 0; i < kVocabSize; ++i) v[static_cast<size_t>(i)] = logit_of(h_f1, i);
            return v;
        }();
        std::vector<ds41::RankedToken> kept;
        const auto ex_f1_next = ds41::draw_filtered(
            l1.data(), kVocabSize, nullptr, {seed, static_cast<uint64_t>(pos_f0 + 1), 1.0}, f95, {}, kept);
        const auto raw_f1_next = ds41::grammar::sample_masked_token_exact(
            l1.data(), kVocabSize, static_cast<uint64_t>(pos_f0 + 1), {seed, 1.0f, 1.0f, 0}, nullptr, 0u, 4);
        sampled[6] = {raw_f0, 0.5};
        sampled[7] = {raw_f1_next.token_id, raw_f1_next.score};
        checked = false;
        REQUIRE(check_winning_fork_locked(
            &engine, 2u, pos_f0 - 1, 0, 5, 6, seed, v_tokens, 8u,
            1, f_slots, f_depths, f_alts, f_lens, f_rows, sampled, 8u, &checked));
        REQUIRE(checked);
        REQUIRE(sampled[6].token_id == ex_f0.token);
        REQUIRE(sampled[7].token_id == ex_f1_next.token);
        REQUIRE(std::memcmp(&sampled[7].best_score, &ex_f1_next.score, sizeof(double)) == 0);

        // Subcase 3E-3: Active grammar (generated >= first_checked) -> Stage 2 stays isolated!
        engine.reqs.at(2u).generated = 2;
        sampled[6] = {raw_f0, 0.5};
        checked = false;
        REQUIRE(check_winning_fork_locked(
            &engine, 2u, pos_f0 - 1, 0, 5, 6, seed, v_tokens, 8u,
            1, f_slots, f_depths, f_alts, f_lens, f_rows, sampled, 8u, &checked));
        REQUIRE(!checked && sampled[6].token_id == raw_f0);
    }

    // --- Case 3F: Faulted primary row, faulted winning fork row, and Stage-2 command failure ---
    {
        const int32_t v_tokens[8] = {5, 10, 20, 21, 22, 23, 30, 99};
        const int32_t f_slots[1] = {1}, f_depths[1] = {0}, f_alts[1] = {30}, f_lens[1] = {1}, f_rows[1] = {6};
        TokenSampleOutput sampled[8]{};
        // Faulted primary row 0 -> Stage 2 skips fork
        sampled[0] = {30, ds41::numeric_guard::fault_score()};
        sampled[6] = {raw_f0, 0.5};
        bool checked = false;
        REQUIRE(check_winning_fork_locked(
            &engine, 1u, pos_f0 - 1, 0, 5, 6, seed, v_tokens, 8u,
            1, f_slots, f_depths, f_alts, f_lens, f_rows, sampled, 8u, &checked));
        REQUIRE(!checked && sampled[6].token_id == raw_f0);

        // Poisoned NaN logit inside winning fork row -> caught by gather & marked faulted!
        sampled[0] = {30, 1.0};
        sampled[6] = {raw_f0, 0.5};
        g_poison_state = h_f0;
        REQUIRE(check_winning_fork_locked(
            &engine, 1u, pos_f0 - 1, 0, 5, 6, seed, v_tokens, 8u,
            1, f_slots, f_depths, f_alts, f_lens, f_rows, sampled, 8u, &checked));
        g_poison_state = 0ULL;
        REQUIRE(checked && sampled[6].faulted());

        // Lost collective command in Stage 2 -> returns false!
        sampled[0] = {30, 1.0};
        sampled[6] = {raw_f0, 0.5};
        engine.cluster.fail_next_cmd = true;
        REQUIRE(!check_winning_fork_locked(
            &engine, 1u, pos_f0 - 1, 0, 5, 6, seed, v_tokens, 8u,
            1, f_slots, f_depths, f_alts, f_lens, f_rows, sampled, 8u, &checked));
        REQUIRE(!checked);
    }

    (void)pos_f1;
    std::printf("[PASS] test_adversarial_edge_cases: cold_shield, EOS, max_tokens, grammar free-prefix + last_token disarm, active grammar isolation, fault & comm failure\n");
}

// ============================================================================
// Test 4: DS41_REDRAW_TEST=1 Fork Coverage (Stage-1 redraw_test on primary +
//         fork rows + Stage-2 winning fork settlement without double-testing)
// ============================================================================
void test_redraw_test_with_forks() {
    std::mt19937_64 rng(0xD541F02CULL);
    const ds41::TokenFilter filters[] = {
        {0.95f, 0, 0.0f},
        {1.00f, 40, 0.0f},
        {1.00f, 0, 0.05f},
    };
    long total_tested_rows = 0;
    long total_tested_lists = 0;
    long total_fork_hits = 0;

    for (const auto& tf : filters) {
        for (int world : {1, 2, 4}) {
            for (bool pass_lists : {true, false}) {
                Ds41Tp4Runtime rt;
                setup_runtime_for_world(rt, world);
                ds41_engine_t engine(rt);
                engine.redraw_test = true;
                engine.pass_lists  = pass_lists;
                engine.decode_scratch.filter_redraw.short_list = true;
                engine.decode_scratch.filter_redraw.reserve(kVocabSize, 32u);
                engine.decode_scratch.grammar_redraw.reserve(kVocabSize, 8u, 32u);

                const uint64_t seed = rng();
                const uint64_t salt = rng();
                const std::vector<int32_t> prompt = {13, 27, 41};
                const ds41::SampleParams sp_in{seed, 1.0f, 1.0f, 0};

                ActiveReq req{};
                req.params.seed        = seed;
                req.params.temperature = 1.0f;
                req.params.top_p       = 1.0f;
                req.params.top_k       = 0;
                req.params.max_tokens  = 32;
                req.slot_id            = 0;
                req.prompt             = prompt;
                req.next_pos           = static_cast<int32_t>(prompt.size()) - 1;
                req.generated          = 0;
                req.filter             = tf;
                engine.reqs[300u]      = std::move(req);

                std::vector<int32_t> seq = prompt;
                for (int step = 0; step < 6; ++step) {
                    auto& r = engine.reqs.at(300u);
                    const int rem = r.params.max_tokens - r.generated;
                    if (rem <= 2) break;
                    const int K = 3;

                    const auto o0 = exact_oracle_draw(seq, salt, sp_in, tf);
                    if (o0.token == kEos) break;
                    // Force depth-0 rejection that hits fork 0 (flen=2) + decoy fork 1 (flen=1)
                    const int32_t d0 = (o0.token + 1) % kVocabSize;
                    const int32_t d1 = (o0.token + 2) % kVocabSize;
                    const int32_t d2 = (o0.token + 3) % kVocabSize;
                    const int32_t alt0 = o0.token;
                    const int32_t alt1 = (o0.token + 4) % kVocabSize;

                    std::vector<int32_t> f0_seq = seq;
                    f0_seq.push_back(alt0);
                    const auto o1 = exact_oracle_draw(f0_seq, salt, sp_in, tf);
                    const int32_t cont0 = o1.token; // force Y-tree continuation hit!
                    f0_seq.push_back(cont0);
                    const auto o2 = exact_oracle_draw(f0_seq, salt, sp_in, tf);

                    const ds41::SampleParams sp_row = row_params(&engine, r, r.params.seed);
                    if (pass_lists) REQUIRE(sp_row.top_k == ds41::token_list::kWanted);

                    std::vector<uint64_t> row_states;
                    std::vector<int32_t>  v_tokens;
                    std::vector<int32_t>  v_positions;
                    std::vector<int32_t>  v_slots;
                    std::vector<ds41::SampleParams> v_sps;

                    std::vector<int32_t> pseq = seq;
                    const int32_t prim_drafts[3] = {d0, d1, d2};
                    row_states.push_back(state_of(pseq, salt));
                    v_tokens.push_back(pseq.back());
                    v_positions.push_back(r.next_pos);
                    v_slots.push_back(0);
                    v_sps.push_back(sp_row);
                    for (int j = 0; j < K; ++j) {
                        pseq.push_back(prim_drafts[j]);
                        row_states.push_back(state_of(pseq, salt));
                        v_tokens.push_back(prim_drafts[j]);
                        v_positions.push_back(r.next_pos + 1 + j);
                        v_slots.push_back(0);
                        v_sps.push_back(sp_row);
                    }

                    // Fork 0 (flen=2) at batch rows 4..5, Fork 1 (flen=1) at batch row 6
                    const int32_t f_slots[2] = {1, 2};
                    const int32_t f_depths[2] = {0, 0};
                    const int32_t f_alts[2] = {alt0, alt1};
                    const int32_t f_lens[2] = {2, 1};
                    const int32_t f_rows[2] = {4, 6};

                    // Fork 0 rows
                    std::vector<int32_t> fs = seq;
                    fs.push_back(alt0);
                    row_states.push_back(state_of(fs, salt));
                    v_tokens.push_back(alt0);
                    v_positions.push_back(r.next_pos + 1);
                    v_slots.push_back(1);
                    v_sps.push_back(sp_row);
                    fs.push_back(cont0);
                    row_states.push_back(state_of(fs, salt));
                    v_tokens.push_back(cont0);
                    v_positions.push_back(r.next_pos + 2);
                    v_slots.push_back(1);
                    v_sps.push_back(sp_row);
                    // Fork 1 row
                    std::vector<int32_t> fs1 = seq;
                    fs1.push_back(alt1);
                    row_states.push_back(state_of(fs1, salt));
                    v_tokens.push_back(alt1);
                    v_positions.push_back(r.next_pos + 1);
                    v_slots.push_back(2);
                    v_sps.push_back(sp_row);

                    std::vector<TokenSampleOutput> sampled;
                    simulate_forward_pass(rt, row_states, v_positions, v_sps, sampled);
                    const int32_t total_rows = static_cast<int32_t>(sampled.size()); // 7 (4 primary + 3 fork)

                    // Stage 1: mirrors 12_step_tp4.cuh:8825-8840 verbatim (including DS41_REDRAW_TEST fork rows!)
                    const uint64_t eq_before = engine.decode_scratch.test_equal;
                    clear_checked_paths(&engine);
                    add_checked_path(&engine, 300u, r, r.params.seed, 0, r.next_pos,
                                     sampled.data(), std::min(K + 1, rem), v_tokens.data() + 1);
                    for (size_t b = 4u; b < sampled.size(); ++b) {
                        engine.decode_scratch.test_rows.push_back(
                            {v_sps[b].seed, static_cast<int32_t>(b), v_slots[b], v_positions[b], v_sps[b].temperature});
                        engine.decode_scratch.test_want.push_back(&sampled[b]);
                    }
                    REQUIRE(check_tokens_locked(&engine));
                    REQUIRE(engine.decode_scratch.test_rows.empty());
                    REQUIRE(engine.decode_scratch.test_equal == eq_before + static_cast<uint64_t>(total_rows));

                    // Stage 2: check_winning_fork_locked settles Fork 0 rows 4..5 without re-running redraw_test!
                    const uint64_t eq_mid = engine.decode_scratch.test_equal;
                    bool fork_checked = false;
                    REQUIRE(check_winning_fork_locked(
                        &engine, 300u, r.next_pos, 0, K, K + 1, r.params.seed,
                        v_tokens.data(), v_tokens.size(), 2, f_slots, f_depths, f_alts, f_lens, f_rows,
                        sampled.data(), sampled.size(), &fork_checked));
                    REQUIRE(fork_checked);
                    REQUIRE(engine.decode_scratch.test_equal == eq_mid); // zero duplicate redraw_test rows!
                    REQUIRE(sampled[0].token_id == o0.token);
                    REQUIRE(sampled[4].token_id == o1.token);
                    REQUIRE(std::memcmp(&sampled[4].best_score, &o1.score, sizeof(double)) == 0);
                    if (o1.token != kEos && rem >= 3) {
                        REQUIRE(sampled[5].token_id == o2.token);
                        REQUIRE(std::memcmp(&sampled[5].best_score, &o2.score, sizeof(double)) == 0);
                    }

                    seq.push_back(o0.token);
                    r.generated++;
                    r.next_pos++;
                    if (o1.token == kEos) break;
                    seq.push_back(o1.token);
                    r.generated++;
                    r.next_pos++;
                    ++total_fork_hits;
                    if (o2.token == kEos || r.generated >= r.params.max_tokens) break;
                    seq.push_back(o2.token);
                    r.generated++;
                    r.next_pos++;
                }
                total_tested_rows  += static_cast<long>(engine.decode_scratch.test_equal);
                total_tested_lists += static_cast<long>(engine.decode_scratch.test_lists);
            }
        }
    }
    REQUIRE(total_tested_rows > 200);
    REQUIRE(total_tested_lists > 100);
    REQUIRE(total_fork_hits > 30);
    std::printf("[PASS] test_redraw_test_with_forks: %ld rows (primary + forks) verified under DS41_REDRAW_TEST=1 (%ld pass lists tested, %ld Y-tree fork hits)\n",
                total_tested_rows, total_tested_lists, total_fork_hits);
}

} // namespace filtered_unlock

int main() {
    filtered_unlock::test_multistep_bit_exact();
    filtered_unlock::test_tvd_zero_chi_square();
    filtered_unlock::test_adversarial_edge_cases();
    filtered_unlock::test_redraw_test_with_forks();
    std::printf("test_filtered_spec_unlock_host: ALL PASS\n");
    return 0;
}
