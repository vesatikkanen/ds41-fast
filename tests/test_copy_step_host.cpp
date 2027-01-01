// Host test of the lines of the decode step that give several chats at once their copied drafts (DS41_EDIT_COPY_CHATS,
// DS41_COPY_DRAFT_CHATS), and of the guard against drafts that do not exist. tests/extract_methods.py cuts them out of the engine, so the lines that ship run here.
#include "../include/ds41_c1_adaptive_depth.hpp"
#include "../include/ds41_copy_compete.hpp"
#include "../include/ds41_corpus_suffix.hpp"
#include "../include/ds41_draft_end.hpp"
#include "../include/ds41_dspark_adapt_blk.hpp"
#include "../include/ds41_edit_copy.hpp"
#include "../include/ds41_edit_copy_multisplit.hpp"
#include "../include/ds41_fast.h"
#include "../include/ds41_numeric_guard.hpp"
#include "../include/ds41_profiled_budget.hpp"
#include "../include/ds41_prompt_lookup.hpp"
#include "../include/ds41_request_spec_state.hpp"
#include "../include/ds41_spec.hpp"
#include "../include/ds41_spec_memory.hpp"
#include "../include/ds41_spec_trace.hpp"
#include "../include/ds41_staged_swa.hpp"
#include "../include/ds41_stochastic_sam.hpp"
#include "../include/ds41_token_list.hpp"
#include "../include/ds41_tp2_cold_shield.hpp"
#include "../include/ds41_tp2_dynamic_k.hpp"
#include "edit_copy_toy.hpp"

#include <cstdio>
#include <cstdlib>
#include <map>
#include <memory>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include <unistd.h>

namespace ds41::runtime { inline constexpr int kMaxSpecK = ds41::kv_layout::kMaxSpecK; }
namespace adapt = ds41::adapt_blk;
using ds41::edit_copy::EditCopy;
using ds41::edit_copy::Offer;

static long g_fail = 0;
#define CHECK(c, ...) do { if (!(c) && ++g_fail < 20) { std::printf("FAIL %s:%d %s: ", __FILE__, __LINE__, #c); std::printf(__VA_ARGS__); std::printf("\n"); } } while (0)

// What a call writes to the log.
template <typename Call>
static std::string logged(const Call& call) {
    std::FILE* file = std::tmpfile();
    std::fflush(stderr);
    const int log = dup(2);
    dup2(fileno(file), 2);
    call();
    std::fflush(stderr);
    dup2(log, 2);
    close(log);
    std::string text;
    std::rewind(file);
    for (int c; (c = std::fgetc(file)) != EOF;) text.push_back(static_cast<char>(c));
    std::fclose(file);
    return text;
}

struct Request {
    std::unique_ptr<EditCopy> edit_copy;
    std::unique_ptr<ds41::pld::PromptLookup> pld_index;
    ds41::CopyPredictionDrafter copy_drafter;
    ds41::AdaptiveWideCopyPolicy wide_copy_policy;
    ds41::RequestSpecState spec_state;
    uint32_t spec_verify_step = 0;
    int next_pos = 0, generated = 0;
    struct { int max_tokens = 1000; uint64_t seed = 1; } params;
};
struct Planner {
    ds41::tp2::DeadRowsTauConfig dead;
    const auto& dead_rows_cfg() const { return dead; }
    double p_cold_ewma() const { return 0.1; }
};
struct Engine {
    std::map<uint64_t, Request> reqs;
    ds41::edit_copy::Config edit_copy_cfg;
    Planner tp2_dynamic_k;
    ds41::stoch_sam::StochasticSamConfig stoch_sam_cfg;
    uint64_t b18_epoch = 0;
    bool copy_draft_enabled = true;
    int copy_draft_max_chats = 0;
    int copy_draft_min_len = 2;
};

struct Text { std::vector<int32_t> prompt, answer; };
// Lists of records. Every second answer repeats its prompt, the others change a key in each record.
static std::vector<Text> texts(Toy& toy) {
    std::vector<Text> out;
    for (int k = 0; k < 12; ++k) {
        std::string prompt, answer;
        for (int i = 0; i < 30; ++i) {
            const auto line = [&](const char* key) {
                return "{\"id\": " + std::to_string(100 + k * i) + ", \"" + key + "\": \"item" + std::string(1, static_cast<char>('a' + k)) +
                       "\", \"open\": " + (i % 3 ? "true" : "false") + "}\n";
            };
            prompt += line("name");
            answer += line(k % 2 ? "name" : "title");
        }
        out.push_back({toy.encode(prompt), toy.encode(answer)});
    }
    return out;
}

// One step after the other with 2 to 9 chats: from the chances of the drafter to the rows of the pass.
static void test_steps(int steps, uint32_t seed) {
    std::mt19937 rng(seed);
    const auto pick = [&](int a, int b) { return a + static_cast<int>(rng() % static_cast<uint32_t>(b - a + 1)); };
    const auto one_in = [&](int n) { return pick(1, n) == 1; };
    const auto part = [&] { return static_cast<float>(rng() >> 8) * 0x1p-24f; }; // the same with every standard library
    Toy toy;
    const auto pool = texts(toy);
    struct { long behind, instead, cut, dead, dead_behind, probes, long_ones, two_long, none_planned; int most; } seen{};

    for (int step = 0; step < steps; ++step) {
        Engine state;
        Engine* engine = &state;
        const int chats = pick(2, 9), max_model_len = 1000;
        engine->edit_copy_cfg = {one_in(4) ? pick(2, 14) : 15, one_in(8) ? pick(0, 8) : 8};
        const bool tp2_gov_step = one_in(2), profiled_budget_step = !one_in(20), profiled_budget_multi = profiled_budget_step;
        const bool budget_prices = tp2_gov_step && one_in(2), tree_v2_step_planned = false;
        const struct { bool stream_prices = false; } step_tree_cost_v2;
        engine->tp2_dynamic_k.dead.enabled = true;
        engine->tp2_dynamic_k.dead.tau = one_in(2) ? 0.25 : (one_in(2) ? 0.9 : 0.97);
        const int pre_partition_elig_count = chats;
        const int probe = one_in(10) ? pick(0, chats - 1) : -1;
        const auto is_tp2_probe = [&](const auto& sds) { return static_cast<int>(sds.req_id) == probe; };
#include "chats.inc"
        const bool several = profiled_budget_step && engine->edit_copy_cfg.max_chats >= 2 && chats <= engine->edit_copy_cfg.max_chats;
        CHECK(edit_copy_chats_step == several, "%d chats, at most %d", chats, engine->edit_copy_cfg.max_chats);

#include "slot.inc"
        ;
        struct Want { std::vector<int32_t> drafted, tokens; std::vector<float> conf; Offer offer = Offer::kNoCopy; int room = 0, planned = 0; };
        std::vector<SpecDecodeSlot> dec_slots;
        std::vector<Want> want(static_cast<size_t>(chats));
        std::vector<int> depth(static_cast<size_t>(chats));
        int max_k_neural = 0;
        for (int& k : depth) max_k_neural = std::max(max_k_neural, k = pick(0, 7));
        const int max_spec_k_cap = max_k_neural;

        // The drafter: right up to some token, then others. The rows of draft_toks are as wide as its deepest draft.
        std::vector<int32_t> draft_toks;
        std::vector<float> draft_confs;
        for (int b = 0; b < chats; ++b) {
            const Text& t = pool[static_cast<size_t>(pick(0, 11))];
            Want& w = want[static_cast<size_t>(b)];
            const auto at = static_cast<size_t>(pick(1, 200));
            Request& r = engine->reqs[static_cast<uint64_t>(b)];
            r.edit_copy = std::make_unique<EditCopy>(tokenizer(toy));
            for (size_t i = 0; i < at; ++i) ds41::edit_copy::commit(r.edit_copy, t.prompt, t.answer[i]);
            r.edit_copy->catch_up();
            r.generated = static_cast<int>(at);
            r.params.max_tokens = one_in(5) ? r.generated + pick(1, 12) : 1000;
            r.next_pos = one_in(7) ? max_model_len - pick(2, 10) : 500;
            w.room = std::max(0, std::min(max_model_len - 1 - r.next_pos, r.params.max_tokens - r.generated - 1));
            const int k_slot = w.planned = std::min(depth[static_cast<size_t>(b)], w.room);

            SpecDecodeSlot sds{};
            sds.req_id = static_cast<uint64_t>(b);
            sds.k_slot = k_slot;
            if (k_slot > 0) {
                sds.neural_idx = static_cast<int32_t>(draft_toks.size() / static_cast<size_t>(max_k_neural));
                const float good = part();
                bool lost = false;
                for (int j = 0; j < max_k_neural; ++j) {
                    lost = lost || part() > good;
                    draft_toks.push_back(lost ? 4 + pick(0, 20) : t.answer[at + static_cast<size_t>(j)]);
                    draft_confs.push_back(good);
                    if (j < k_slot) { w.drafted.push_back(draft_toks.back()); w.conf.push_back(good); }
                }
            }
            const bool copy_sampler_ok = !one_in(8);
#include "may.inc"
            CHECK(sds.offer_copy == (several && copy_sampler_ok && b != probe && (k_slot > 0 || !tp2_gov_step)), "chat %d may get a copy", b);
            seen.none_planned += several && tp2_gov_step && k_slot == 0;
            dec_slots.push_back(std::move(sds));
        }

        // The chances. What the chat should get is what offer() says for its own text and its own drafts.
        std::vector<std::vector<float>> cg_surv_probs;
        int longest_copy = 0, longest = 0;
        const int verify_limit = one_in(4) ? 512 : ds41::staged_swa::kMaxStagedRows;
        const int want_offer_k_cap = (verify_limit > ds41::staged_swa::kMaxStagedRows)
            ? std::min(engine->edit_copy_cfg.max_k, ds41::kv_layout::kMaxCopyK)
            : engine->edit_copy_cfg.max_k;
        for (auto& sds : dec_slots) {
            Want& w = want[sds.req_id];
            std::vector<float> surv, chances;
            float all = 1.f;
            for (const float c : w.conf) surv.push_back(all *= c);
            chances = surv;
            w.tokens = w.drafted;
            if (sds.offer_copy && profiled_budget_multi) {
                std::vector<int32_t> copy;
                w.offer = ds41::edit_copy::offer(engine->reqs.at(sds.req_id).edit_copy, std::min(want_offer_k_cap, w.room),
                                                 w.drafted.empty() ? nullptr : w.drafted.data(), chances, copy);
                if (w.offer == Offer::kInstead) w.tokens = copy;
                if (w.offer == Offer::kBehind) w.tokens.insert(w.tokens.end(), copy.begin(), copy.end());
                if (w.offer != Offer::kNoCopy) longest = std::max(longest, static_cast<int>(w.tokens.size()));
            }
#include "offer.inc"
            CHECK(surv == chances, "the budget sees the chances of all drafts of chat %d", static_cast<int>(sds.req_id));
            CHECK(sds.k_slot == static_cast<int>(w.tokens.size()), "%d drafts, want %zu", sds.k_slot, w.tokens.size());
            cg_surv_probs.push_back(std::move(surv));
        }
        CHECK(longest_copy == longest, "longest copy %d, want %d", longest_copy, longest);

        // The rows.
        const ds41::profiled_budget::Config pcfg;
        const int max_rows_cap = pick(chats, 64);
        const float mean_ctx = 1000.f;
        const std::vector<float> finish_w;
#include "plan.inc"
        std::vector<int> pruned_ks = plan_rows(pcfg.cost).drafts;
        const std::vector<int> planned = pruned_ks;
        for (size_t i = 0; i < dec_slots.size(); ++i) {
#include "probe.inc"
#include "cut.inc"
        }
        std::vector<int> after_budget;
        for (const auto& sds : dec_slots) after_budget.push_back(sds.k_slot);
#include "dead.inc"

        int rows = 0, long_ones = 0;
        for (size_t i = 0; i < dec_slots.size(); ++i) {
            auto& sds = dec_slots[i];
            const Want& w = want[i];
            const bool is_probe = static_cast<int>(i) == probe;
            const int all = static_cast<int>(w.tokens.size()), asked = is_probe ? std::max(planned[i], 1) : planned[i];
            CHECK(after_budget[i] == std::min(all, asked), "chat %zu: %d drafts of %d, the budget gave %d", i, after_budget[i], all, asked);
            // Doomed rows: judged by the drafter's own tokens. If one of them goes, everything behind it goes.
            int left = after_budget[i];
            const int own = w.offer == Offer::kInstead ? 0 : std::min(left, static_cast<int>(w.drafted.size()));
            if (tp2_gov_step && !budget_prices && own > 0) {
                auto dead = engine->tp2_dynamic_k.dead;
                if (is_probe) dead.min_live_drafts = std::max(dead.min_live_drafts, 1u);
                const int live = static_cast<int>(ds41::tp2::live_draft_depth(static_cast<uint32_t>(own), w.conf.data(), dead, 0.1, false));
                if (live < own) { seen.dead_behind += left > own; left = live; ++seen.dead; }
            }
            CHECK(sds.k_slot == left, "chat %zu: %d drafts, want %d", i, sds.k_slot, left);
#include "split.inc"
            ds41::spec_trace::BatchStep::Request q{};
#include "trace.inc"
            const int neural = w.offer == Offer::kInstead ? 0 : std::min(left, static_cast<int>(w.drafted.size()));
            CHECK(sds.k_neural == neural && q.neural == neural, "chat %zu: %d of %d from the drafter, want %d, trace %d", i, sds.k_neural, sds.k_slot, neural, q.neural);
            const bool instead = w.offer == Offer::kInstead && left > 0;
            CHECK(sds.used_copy_draft == instead && (!instead || (sds.neural_idx == -1 && sds.draft_source == ds41::c1::DraftSource::EditCopy)), "chat %zu: whose drafts", i);
            CHECK(sds.k_slot <= w.room && sds.k_slot <= 15, "chat %zu: %d drafts, room for %d", i, sds.k_slot, w.room);
            for (int j = 0; j < sds.k_slot && j < all; ++j)
                CHECK(sds.draft_token_at(j, draft_toks, max_k_neural) == w.tokens[static_cast<size_t>(j)], "chat %zu: draft %d of %d", i, j, sds.k_slot);
            rows += sds.rows();
            long_ones += sds.rows() > 9;
            seen.most = std::max(seen.most, sds.k_slot);
            seen.behind += w.offer == Offer::kBehind && left > neural;
            seen.instead += instead;
            seen.cut += w.offer != Offer::kNoCopy && after_budget[i] < all;
            seen.probes += is_probe;
        }
        CHECK(rows <= std::max(max_rows_cap, chats) + (probe >= 0), "%d rows, limit %d", rows, max_rows_cap);
        seen.long_ones += long_ones;
        seen.two_long += long_ones >= 2;
    }
    std::printf("%d steps: %ld copies behind the drafter, %ld in its place, %ld shortened by the budget, %ld by doomed rows (%ld with a copy), "
                "%ld with more than 9 rows, %ld steps with two of these, %ld probes, %ld without planned drafts\n",
                steps, seen.behind, seen.instead, seen.cut, seen.dead, seen.dead_behind, seen.long_ones, seen.two_long, seen.probes, seen.none_planned);
    CHECK(seen.most == 15 && seen.behind && seen.instead && seen.cut && seen.dead_behind && seen.two_long && seen.probes && seen.none_planned, "every case came up");
}

// The word-for-word lookup in front of the drafter: with how many chats it runs, and that a chat with an offer skips it.
static void test_lookup() {
    Toy toy;
    const Text text = texts(toy)[1];
    // Whether the lookup drafts for one of `chats` chats.
    const auto drafts = [&](Engine* engine, int chats, bool offered) {
        struct { bool pld = false; } none;
        Request r;
        r.pld_index = std::make_unique<ds41::pld::PromptLookup>();
        r.pld_index->append_batch(text.prompt.data(), text.prompt.size());
        r.pld_index->append_batch(text.answer.data(), 40);
        r.next_pos = 500;
#include "slot.inc"
        ;
        SpecDecodeSlot sds{};
        sds.offer_copy = offered;
        const int pre_partition_elig_count = chats, active_decode = chats, k_slot = 5, max_k_pos = 100, max_k_gen = 100, draft_room = 60;
        const int draft_row_limit = 64, total_verify_rows = 0, rows_reserved = 0;
        const bool pld_c1_attempted = none.pld, allow_copy_slot = true, allow_stoch_sam_slot = false, binv_exact = true, can_exact_bv_slot = false;
        const bool adapt_wide_step = chats >= 8;
        bool any_block_verify_draft = false;
        const auto is_tp2_probe = [](const auto&) { return false; };
#include "rule.inc"
#include "lookup.inc"
        CHECK(!any_block_verify_draft, "greedy");
        CHECK(!sds.used_copy_draft || sds.draft_token_at(0, {}, 0) == text.answer[40], "the token that follows");
        return sds.used_copy_draft;
    };
    std::string log;
    const auto most = [&](const char* setting, bool enabled, bool offered) { // runs with 1 to this many chats
        Engine state;
        Engine* eng = &state;
        setting ? setenv("DS41_COPY_DRAFT_CHATS", setting, 1) : unsetenv("DS41_COPY_DRAFT_CHATS");
        log = logged([&] {
#include "read.inc"
        });
        unsetenv("DS41_COPY_DRAFT_CHATS");
        eng->copy_draft_enabled = enabled;
        int n = 0;
        for (int chats = 1; chats <= 16; ++chats) if (drafts(eng, chats, offered)) { CHECK(n == chats - 1, "%s: from 1 chat on", setting ? setting : "unset"); n = chats; }
        return n;
    };
    for (const char* any : {static_cast<const char*>(nullptr), "", "0", "16", "1000"}) CHECK(most(any, true, false) == 16, "%s: with any number", any ? any : "unset");
    CHECK(most("1", true, false) == 1 && most("2", true, false) == 2 && most("4", true, false) == 4 && most("8", true, false) == 8, "at most this many");
    CHECK(log.empty(), "a good number needs no line in the log");
    for (const char* bad : {"many", "4x", "-1", "99999999999999999999"})
        CHECK(most(bad, true, false) == 16 && log.find("DS41_COPY_DRAFT_CHATS is not a number") != std::string::npos, "%s: the default stays, and the log says so", bad);
    CHECK(most(nullptr, false, false) == 0 && most("4", false, false) == 0, "DS41_COPY_DRAFT=0: never");
    CHECK(most(nullptr, true, true) == 0 && most("4", true, true) == 0, "a chat that is offered a copy with changes does not ask it");
}

// Word-for-word copies behind the drafter's tokens, from the cut of the row budget to the tokens that go out, over whole
// answers: which chat gets one, and that every draft that holds is committed, a copied one too.
struct Tails {
    struct Chat {
        ds41::RequestSpecState spec_state;
        ds41::c1::C1AdaptiveDepthState c1_adapt_state;
        ds41::AdaptiveWideCopyPolicy wide_copy_policy;
        ds41::CopyPredictionDrafter copy_drafter;
        std::unique_ptr<EditCopy> edit_copy;
        std::unique_ptr<ds41::pld::PromptLookup> pld_index;
        std::unique_ptr<ds41::SkeletonSamIndex> sam; // three Sparks
        std::vector<int32_t> history, truth; // the answer it gives, whatever is drafted
        int next_pos = 0, generated = 0;
        int32_t last_token = 0;
        bool ignore_eos = true;
        struct { float temperature = 0.f; int max_tokens = 0; } params;
        struct { bool on() const noexcept { return false; } } filter;
        struct { void append_token(int32_t, uint64_t) {} } kv;
        void on_committed_token(int32_t t) { pld_index->append(t); if (sam) sam->append_tokens(&t, 1); history.push_back(t); }
    };
    struct State {
        std::map<uint64_t, Chat> reqs;
        ds41::stoch_sam::StochasticSamConfig stoch_sam_cfg;
        ds41::edit_copy::Config edit_copy_cfg;
        ds41::c1::C1AdaptConfig c1_adapt_cfg;
        struct { bool sweep = false; } profiled_budget_cfg;
        struct { bool cold_shield_enabled() const { return false; } int logits_buf_rows() const { return 64; } } tp4_runtime;
        ds41::corpus_suffix::CorpusSuffixConfig corpus_suffix_cfg;
        ds41::corpus_suffix::ReadOnlyCorpusSuffixTree corpus_suffix_tree;
        ds41::StaticSpecCostTable static_spec_cost;
        std::vector<std::vector<int32_t>> slot_history;
        ds41::spec_mem::PersistentSpecMemory spec_memory;
        std::unique_ptr<ds41::tage_ras::TageRasPredictor> tage_ras;
        bool sam_chain_enabled = true, spec_mem_enabled = false, use_tp4_runtime = true, copy_compete_enabled = false;
        int sam_chain_max = 4, copy_draft_min_len = 2;
    };
    long renamed = 0, renamed_held = 0; // from earlier text with other names
    long steps = 0, behind = 0, behind_cut = 0, copied = 0, partly = 0;

    void run(int chats, uint32_t seed, bool names) {
        std::mt19937 rng(seed);
        const auto pick = [&](int a, int b) { return a + static_cast<int>(rng() % static_cast<uint32_t>(b - a + 1)); };
        State state;
        State* engine = &state;
        engine->slot_history.resize(static_cast<size_t>(chats));
#include "slot.inc"
        ;
        const int max_k_neural = 5, max_model_len = 100000, verify_limit = 64, batch_row_limit = 64, b2_k_limit = ds41::runtime::kMaxSpecK;
        const auto step_verify_mode = ds41::bverify::SpecVerifyMode::Gumbel;
        const bool c1_edit_copy_step = false, budget_step = false, profiled_budget_step = true, binv_exact = true, c1_bayes_tree_active = false, routing_step = false;
        const bool sam_chain_conc_ok = true; // as with DS41_SAM_CHAIN_MAX_B=3
        const int planned_num_forks = 0;
        const double c1_kv_delta_ms = 0.0;
        const ds41::c1::TreeCostV2Config step_tree_cost_v2;
        const struct { int add = 0; } long_draft;
        const std::vector<int32_t> c1_corpus_tail_planned;
        constexpr size_t kQueryHistTail = 64u;
        std::vector<int32_t> query_tail;
        const auto is_tp2_probe = [](const auto&) { return false; };

        for (int b = 0; b < chats; ++b) { // an answer that repeats pieces of its prompt
            Chat& r = engine->reqs[static_cast<uint64_t>(b)];
            std::vector<int32_t> prompt;
            for (int i = 0; i < 400; ++i) prompt.push_back(10 + pick(0, 3000));
            // One shape with three names, first in the prompt and then with new names in the answer.
            const auto shape = [&](std::vector<int32_t>& to, int32_t name) {
                for (int i = 0; i < 24; ++i) to.push_back(name + (i % 3 == 1 ? 1 : i % 5 == 4 ? 2 : 0));
            };
            shape(prompt, 7100);
            while (r.truth.size() < 300) {
                const int from = pick(0, 370), n = pick(8, 30);
                r.truth.insert(r.truth.end(), prompt.begin() + from, prompt.begin() + from + n);
                r.truth.push_back(4000 + pick(0, 3000));
                shape(r.truth, 10000 + 10 * static_cast<int32_t>(r.truth.size()));
            }
            r.params.max_tokens = static_cast<int>(r.truth.size());
            r.pld_index = std::make_unique<ds41::pld::PromptLookup>();
            r.pld_index->append_batch(prompt.data(), prompt.size());
            if (names) {
                r.sam = std::make_unique<ds41::SkeletonSamIndex>();
                r.sam->append_tokens(prompt.data(), prompt.size());
            }
            r.history = prompt;
            r.on_committed_token(r.last_token = r.truth[0]);
            r.generated = 1;
        }
        std::vector<std::vector<int32_t>> out(static_cast<size_t>(chats));
        for (int b = 0; b < chats; ++b) out[static_cast<size_t>(b)].push_back(engine->reqs[static_cast<uint64_t>(b)].truth[0]);

        for (bool open = true; open && g_fail < 50;) {
            std::vector<SpecDecodeSlot> dec_slots;
            std::vector<int32_t> draft_toks;
            std::vector<float> draft_confs;
            std::vector<int> planned, kept;
            for (auto& [id, r] : engine->reqs) {
                if (r.generated >= r.params.max_tokens) continue;
                const int left = r.params.max_tokens - r.generated - 1;
                r.next_pos = static_cast<int>(r.history.size()) - 1;
                SpecDecodeSlot sds{};
                sds.req_id = id;
                sds.slot_id = static_cast<int32_t>(id);
                sds.base_pos = r.next_pos;
                engine->slot_history[static_cast<size_t>(id)] = r.history;
                sds.k_slot = std::min(max_k_neural, left);
                planned.push_back(sds.k_slot);
                if (sds.k_slot > 0) {
                    sds.neural_idx = static_cast<int32_t>(draft_confs.size()) / max_k_neural;
                    const int wrong = pick(0, 9); // the first token the drafter has wrong, mostly none
                    for (int j = 0; j < max_k_neural; ++j) {
                        draft_toks.push_back(j < sds.k_slot && j != wrong ? r.truth[static_cast<size_t>(r.generated + j)] : 9000 + j);
                        draft_confs.push_back(0.9f);
                    }
                }
                dec_slots.push_back(std::move(sds));
            }
            if (dec_slots.empty()) break;
            ++steps;
            // The row budget gives some chats fewer tokens.
            for (size_t i = 0; i < dec_slots.size(); ++i) {
                kept.push_back(pick(0, 1) ? planned[i] : pick(0, planned[i]));
                if (dec_slots[i].k_slot > 0) dec_slots[i].keep_drafts(kept[i]);
            }
            int cur_batch_rows = 0;
            for (auto& sds : dec_slots) {
#include "split.inc"
                cur_batch_rows += sds.k_slot + 1;
            }
            const std::vector<int> sam_slot_lead_caps(dec_slots.size(), ds41::runtime::kMaxSpecK);

            // What each chat should get: what the lookup says for its text and its own drafts.
            std::vector<std::vector<int32_t>> want(dec_slots.size());
            for (size_t i = 0; i < dec_slots.size(); ++i) {
                const Chat& r = engine->reqs.at(dec_slots[i].req_id);
                const int k = kept[i], room = std::min({4, ds41::runtime::kMaxSpecK - k, r.params.max_tokens - r.generated - 1 - k});
                if (k < 1 || room < 2) continue;
                std::vector<int32_t> text(r.history.end() - 65, r.history.end());
                text.insert(text.end(), draft_toks.begin() + dec_slots[i].neural_idx * max_k_neural, draft_toks.begin() + dec_slots[i].neural_idx * max_k_neural + k);
                const auto copy = r.pld_index->propose_for_tail(text.data(), text.size(), room);
                if (copy.count >= 2) want[i].assign(copy.tokens, copy.tokens + copy.count);
                else if (names) want[i] = r.sam->extend_chain(text, room);
                if (want[i].size() < 2) { want[i].clear(); continue; }
                if (copy.count < 2) {
                    ++renamed;
                    const auto next = r.truth.begin() + r.generated + k;
                    renamed_held += std::equal(want[i].begin(), want[i].end(), next);
                }
                ++behind;
                behind_cut += k < planned[i];
            }
#include "tail.inc"
            int rows = 0;
            for (size_t i = 0; i < dec_slots.size(); ++i) {
                const auto& sds = dec_slots[i];
                CHECK(sds.sam_chain_tokens == want[i], "%zu chats: %zu tokens behind %d of %d, want %zu", dec_slots.size(), sds.sam_chain_tokens.size(), kept[i], planned[i], want[i].size());
                CHECK(sds.k_slot == kept[i] + static_cast<int>(want[i].size()) && sds.k_neural == kept[i], "chat %zu: %d drafts", i, sds.k_slot);
                rows += sds.k_slot + 1;
            }
            CHECK(rows == cur_batch_rows, "%d rows, counted %d", rows, cur_batch_rows);

            // The pass: every row draws the next token of the answer as long as the drafts in front of it hold.
            struct Drawn { int32_t token_id; };
            struct { std::vector<Drawn> sampled; } fout;
            for (auto& sds : dec_slots) {
                const Chat& r = engine->reqs.at(sds.req_id);
                sds.batch_offset = static_cast<int32_t>(fout.sampled.size());
                bool holds = true;
                for (int j = 0; j <= sds.k_slot; ++j) {
                    const int32_t next = r.truth[static_cast<size_t>(r.generated + j)];
                    fout.sampled.push_back({holds ? next : 8000 + j});
                    holds = holds && j < sds.k_slot && sds.draft_token_at(j, draft_toks, max_k_neural) == next;
                }
            }
            const int32_t live_rows = std::numeric_limits<int32_t>::max();
            std::vector<ds41_step_token_t> produced;
            std::vector<uint64_t> finished_ids;
            for (size_t i = 0; i < dec_slots.size(); ++i) {
                const auto& sds = dec_slots[i];
                Chat& r = engine->reqs.at(sds.req_id);
                int right = 0;
                while (right < sds.k_slot && sds.draft_token_at(right, draft_toks, max_k_neural) == r.truth[static_cast<size_t>(r.generated + right)]) ++right;
                const int before = r.generated;
                int32_t step_emit_toks[ds41::kv_layout::kMaxCopyK + 8]{};
                int step_emit_n = 0, accepted_primary = 0;
                bool took_sibling = false;
                int32_t hit_fork_idx = -1, cut_hit = 0, end_hit = 0;
                // No fork, no block verify.
                struct { int accepted_primary, num_emitted; bool took_sibling; int32_t emitted_tokens[16]; } fork_vr{};
                struct Block { int accepted_drafts, fork_took_sib_idx; int32_t final_token, fork_sib_bonus_tok, fork_sib_bonus_tok2; };
                const std::vector<Block> bv_outs;
                const bool is_fork_slot0 = false, used_fork_exact_fp64 = false, used_bv = false, bv_sparse_fork_active = false, fork0_is_union_copy = false, fork0_union_extended_alt0 = false;
                const int fork_active_count = 0;
                const int32_t fork_depths[4]{}, fork_alt_toks[4]{}, fork_lens[4]{}, fork_sib_batch_rows[4]{}, fork_cont_toks[14]{};
#include "live.inc"
#include "accept.inc"
                (void)hit_fork_idx;
                const bool grammar_inc_check = false, quarantined = false;
                const auto check_sampled_row = [](const Chat&, uint64_t, const Drawn&) { return true; };
                const auto advance_req_grammar_locked = [](const Chat&, uint64_t, int32_t, bool&) { return true; };
                int emitted = 0, accepted_drafts = 0;
                bool req_done = false;
                int32_t last_emitted_tok = r.last_token;
                const int stream_count = step_emit_n;
                produced.clear();
#include "commit.inc"
                r.last_token = last_emitted_tok;
                CHECK(accepted_primary == right && accepted_drafts == right && emitted == right + 1, "%d of %d drafts hold, %d counted, %d tokens go out", right, sds.k_slot, accepted_primary, emitted);
                CHECK(produced.size() == static_cast<size_t>(emitted) && r.generated == before + emitted, "every token goes out once");
                CHECK(req_done == (r.generated == r.params.max_tokens) && finished_ids.empty() == !req_done, "the end");
                finished_ids.clear();
                for (size_t j = 0; j < produced.size(); ++j) {
                    const bool copy = static_cast<int>(j) < right && static_cast<int>(j) >= kept[i];
                    CHECK(produced[j].request_id == sds.req_id, "a token of chat %d goes to chat %d", static_cast<int>(sds.req_id), static_cast<int>(produced[j].request_id));
                    CHECK(produced[j].token_id == r.truth[static_cast<size_t>(before) + j], "token %zu", j);
                    CHECK(produced[j].from_sam == copy, "token %zu of %d from the drafter: marked %d", j, kept[i], produced[j].from_sam);
                    out.at(static_cast<size_t>(produced[j].request_id)).push_back(produced[j].token_id);
                    copied += copy;
                }
                partly += right > kept[i] && right < sds.k_slot;
            }
        }
        for (auto& [id, r] : engine->reqs) CHECK(out[static_cast<size_t>(id)] == r.truth, "the whole answer of chat %d", static_cast<int>(id));
    }
};
static void test_tails() {
    Tails t;
    for (const int chats : {1, 2, 3})
        for (uint32_t seed = 1; seed <= 8; ++seed) t.run(chats, seed, false);
    CHECK(t.renamed == 0, "without the index of renamed copies there are none");
    Tails three;
    for (const int chats : {1, 2}) for (uint32_t seed = 1; seed <= 8; ++seed) three.run(chats, seed, true);
    std::printf("three Sparks: %ld copies with other names, %ld of them held\n", three.renamed, three.renamed_held);
    CHECK(three.renamed_held > 0 && three.renamed > three.renamed_held, "every case came up");
    std::printf("%ld steps: %ld copies behind the drafter's tokens, %ld of them behind a cut, %ld copied tokens committed, %ld copies held in part\n",
                t.steps, t.behind, t.behind_cut, t.copied, t.partly);
    CHECK(t.behind > t.behind_cut && t.behind_cut && t.copied && t.partly, "every case came up");
}

// A copied token that does not exist, at every depth of the longest copy: only its chat ends, token 0 takes its place, and
// nothing else of the slot changes. The entries per depth of the drafter's own tokens end before a long copy does.
static void test_guard() {
    constexpr int kLong = ds41::kv_layout::kMaxCopyK, max_k_neural = 5;
    static_assert(kLong == 15 && ds41::runtime::kMaxSpecK == 8);
    struct Chat {
        ds41::numeric_guard::Fault fault = ds41::numeric_guard::Fault::kNone;
        bool faulted() const { return fault == ds41::numeric_guard::Fault::kUncertified; }
    };
    struct { std::map<uint64_t, Chat> reqs; } state;
    auto* engine = &state;
#include "slot.inc"
    ;
    const int fork_active_count = 0;
    int32_t fork_lens[4]{}, fork_alt_toks[4]{}, fork_cont_toks[14]{};
    const int32_t fork_sib_batch_rows[4]{};
    struct { int32_t alt_tok[4], cont_tok[14]; } pending_prepare_fork_cmd{};
    for (int depth = 1; depth <= kLong; ++depth) for (const bool behind : {false, true}) for (const int32_t bad : {ds41::kVocabSize, -1}) {
        if (behind && depth > ds41::runtime::kMaxSpecK) continue; // a copy behind the drafter ends there
        state.reqs = {{0u, {}}, {1u, {}}};
        std::vector<int32_t> draft_toks(static_cast<size_t>(max_k_neural), 100), v_tokens;
        std::vector<SpecDecodeSlot> dec_slots(2);
        for (size_t i = 0; i < 2; ++i) {
            auto& sds = dec_slots[i];
            sds.req_id = i;
            sds.batch_offset = static_cast<int32_t>(v_tokens.size());
            sds.used_copy_draft = !behind || i == 1;
            if (sds.used_copy_draft) {
                sds.draft_source = ds41::c1::DraftSource::EditCopy;
                sds.k_slot = kLong;
                sds.copy_tokens.assign(static_cast<size_t>(kLong), 200);
            } else {
                sds.neural_idx = 0;
                sds.k_neural = max_k_neural;
                sds.sam_chain_tokens.assign(3, 300);
                sds.k_slot = max_k_neural + 3;
            }
            // What stands behind the entries of the drafter's tokens looks like a token that does not exist.
            std::fill(std::begin(sds.p19c_h_bucket), std::end(sds.p19c_h_bucket), uint8_t{0xff});
            std::fill(std::begin(sds.p19c_sam_order), std::end(sds.p19c_sam_order), -1);
            std::fill(std::begin(sds.p19c_sam_cross), std::end(sds.p19c_sam_cross), uint8_t{0xff});
            std::fill(std::begin(sds.draft_survival), std::end(sds.draft_survival), -1.0f);
            for (auto& spec : sds.sam_specs) spec = ds41::stoch_sam::SamProposalSpec::point_mass(400, 7);
            if (i == 0) {
                sds.draft_slot_at(depth - 1, draft_toks, max_k_neural) = bad;
                if (depth <= ds41::runtime::kMaxSpecK) sds.sam_specs[depth - 1].sam_tok = bad;
            }
            v_tokens.push_back(500);
            for (int j = 0; j < sds.rows() - 1; ++j) v_tokens.push_back(sds.draft_token_at(j, draft_toks, max_k_neural));
        }
        const auto rows_before = v_tokens;
        const int total_verify_rows = static_cast<int>(v_tokens.size());
        const std::string log = logged([&] {
#include "guard.inc"
        });
        CHECK(log.find("req=0 ") != std::string::npos && log.find(": draft " + std::to_string(depth - 1) + " is token " + std::to_string(bad)) != std::string::npos, "depth %d: %s", depth, log.c_str());
        CHECK(state.reqs[0].faulted() && !state.reqs[1].faulted(), "depth %d: only the chat of the bad token ends", depth);
        for (int row = 0; row < total_verify_rows; ++row)
            CHECK(v_tokens[static_cast<size_t>(row)] == (row == depth ? 0 : rows_before[static_cast<size_t>(row)]), "depth %d: row %d", depth, row);
        for (size_t i = 0; i < 2; ++i) {
            const auto& sds = dec_slots[i];
            for (int j = 0; j < sds.k_slot; ++j)
                CHECK(sds.draft_token_at(j, draft_toks, max_k_neural) == v_tokens[static_cast<size_t>(sds.batch_offset + 1 + j)], "depth %d: draft %d of chat %zu", depth, j, i);
            for (int j = 0; j < ds41::runtime::kMaxSpecK; ++j) {
                const bool cleared = i == 0 && j == depth - 1;
                const auto& spec = sds.sam_specs[j];
                CHECK(cleared ? spec.sam_tok == -1 && spec.kind == ds41::stoch_sam::SamProposalKind::PureNeural : spec.sam_tok == 400 && spec.match_order == 7, "depth %d: entry %d of chat %zu", depth, j, i);
                CHECK(sds.p19c_h_bucket[j] == 0xff && sds.p19c_sam_order[j] == -1 && sds.p19c_sam_cross[j] == 0xff && sds.draft_survival[j] == -1.0f,
                      "depth %d: something behind the entries of chat %zu changed", depth, i);
            }
        }
    }
}

int main() {
    test_guard();
    test_lookup();
    test_tails();
    test_steps(3600, 1);
    if (g_fail) std::printf("%ld checks failed\n", g_fail);
    else std::printf("copies in the step: all checks passed\n");
    return g_fail != 0;
}
