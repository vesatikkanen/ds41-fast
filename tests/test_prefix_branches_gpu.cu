// One Spark, real pack: seven helpers with one beginning, four turns each, with DS41_PREFIX_BRANCHES=0 and =1. Another state is
// dropped, so other requests find their text in the cache, and every output token must still be the same.
// It does not show that the switch saves time, or that it drops the right states (test_prefix_branches_host.cpp). Nor does it
// cover requests at the same time, sampling, thinking, cancelled prompts, pictures, long answers, or two and four Sparks.
#include "ds41_fast.h"
#include <cstdio>
#include <cstdlib>
#include <vector>

#define REQUIRE(x) do { if (!(x)) { std::fprintf(stderr, "FAIL %d: %s\n", __LINE__, #x); std::exit(1); } } while (0)

using Tokens = std::vector<int32_t>;
struct Run {
    Tokens output;
    std::vector<uint32_t> cached;
};

static Run run(const char* pack, const char* branches) {
    REQUIRE(setenv("DS41_PREFIX_BRANCHES", branches, 1) == 0);
    ds41_init_cfg_t cfg{};
    cfg.abi_version = DS41_ABI_VERSION;
    cfg.world_size = 1;
    cfg.max_slots = 16;
    cfg.max_model_len = cfg.kv_pool_tokens = 262144;
    cfg.reuse_exact = cfg.enable_skeleton_sam = cfg.enable_conf_alloc = cfg.enable_prefill_repl = 1;
    cfg.pack_path = pack;
    ds41_engine_t* e = nullptr;
    REQUIRE(ds41_engine_create(&cfg, &e) == DS41_OK && e);
    ds41_engine_info_t info{};
    REQUIRE(ds41_engine_info(e, &info) == DS41_OK && (info.capabilities & DS41_CAP_LOSSLESS_0ULP));
    Run r;
    auto ask = [&](Tokens prompt) {
        ds41_req_params_t p{};
        p.request_id = 1 + r.cached.size();
        p.top_p = 1;
        p.max_tokens = 8;
        ds41_submit_opts_t opts{};
        opts.ignore_eos = 1;
        uint32_t cached = 0;
        REQUIRE(ds41_engine_submit_ex(e, &p, prompt.data(), prompt.size(), &opts, &cached) == DS41_OK);
        r.cached.push_back(cached);
        int emitted = 0;
        for (int step = 0; step < 256; ++step) {
            ds41_step_token_t out[64];
            size_t n = 0;
            REQUIRE(ds41_engine_step(e, out, 64, &n) == DS41_OK);
            for (size_t j = 0; j < n; ++j) {
                REQUIRE(out[j].request_id == p.request_id && out[j].token_id >= 0);
                r.output.push_back(out[j].token_id);
                prompt.push_back(out[j].token_id);
                ++emitted;
                if (out[j].is_finished) {
                    REQUIRE(out[j].finish_reason == 2 && emitted == p.max_tokens && j + 1 == n);
                    return prompt;
                }
            }
        }
        REQUIRE(false);
        return prompt;
    };
    Tokens root(8192);
    for (size_t i = 0; i < root.size(); ++i) root[i] = 1000 + (i * 73) % 5000;
    ask(root);
    std::vector<Tokens> chats(7, root);
    for (int turn = 0; turn < 4; ++turn) {
        for (int h = 0; h < 7; ++h) {
            auto& q = chats[h];
            q.insert(q.end(), turn ? 384 : 1800, 100 + 10 * turn + h);
            q = ask(q);
        }
    }
    ds41_prefix_stats_t stats{};
    REQUIRE(ds41_engine_prefix_stats(e, &stats) == DS41_OK && stats.shared_adoptions > 0);
    std::printf("branches=%s prefilled=%llu\n", branches, static_cast<unsigned long long>(stats.prefilled_tokens_total));
    ds41_engine_destroy(e);
    return r;
}

int main(int argc, char** argv) {
    REQUIRE(argc == 2);
    const auto off = run(argv[1], "0");
    const auto on = run(argv[1], "1");
    REQUIRE(off.cached != on.cached);
    REQUIRE(off.output == on.output);
    std::printf("test_prefix_branches_gpu: %zu identical tokens\n", on.output.size());
}
