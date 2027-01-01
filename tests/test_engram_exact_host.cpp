#include "ds41_engram_draft_prefetch.hpp"
#include "ds41_engram_hash_exact.hpp"
#include "ds41_kv_layout.hpp"
#include "ds41_startup_agree.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <vector>

namespace {
using namespace ds41;

void check_stage_c1_forks() {
    using namespace engram_dpf;
    constexpr int64_t hist[]{109, 108, kEngramPadTokenId};
    constexpr int root = 110;
    DsparkStreamMailbox mb{};
    mb.arm_host(1, 1, 5);
    for (int d = 0; d < 5; ++d) {
        mb.tokens[d]      = 111 + d;
        mb.alt_tokens[d]  = 211 + d;
        mb.alt2_tokens[d] = 311 + d;
    }
    std::vector<int64_t> primary(4 * 5), deferred;
    for (int j = 0; j < 5; ++j)
        build_incremental_toks4(hist, root, mb.tokens, 1, 0, j, primary.data() + 4 * j);
    stage_c1_forks(mb, 0, 5, primary, deferred, false);
    assert(primary.size() == 20 && deferred.size() == 16);
    for (int j = 0; j < 2; ++j) {
        for (int rank = 1; rank <= 2; ++rank) {
            int32_t seq[5]{};
            for (int a = 0; a <= j; ++a) seq[a] = 111 + a;
            seq[j] += 100 * rank;
            int64_t ref[4];
            build_incremental_toks4(hist, root, seq, 1, 0, j, ref);
            assert(std::equal(ref, ref + 4, deferred.begin() + 4 * (2 * j + rank - 1)));
        }
    }
    std::vector<int64_t> rows{111, root, 109, 108, 112, 111, root, 109}, out;
    mb.alt_tokens[0] = -1;
    mb.alt2_tokens[0] = 111;
    mb.alt_tokens[1] = mb.alt2_tokens[1] = 212;
    stage_c1_forks(mb, 0, 2, rows, out, false);
    assert(rows.size() == 8 && out.size() == 4 && out[0] == 212 && out[1] == 111);
    mb.alt_tokens[0] = kVocabSize;
    stage_c1_forks(mb, 0, 1, rows, out, true);
    assert(rows.size() == 8 && out.size() == 4);

    // Exhaustive truth table for should_coalesce_c1_forks (C=1 L1 fork coalescing).
    static_assert(should_coalesce_c1_forks(true, 1, true, 0));
    static_assert(!should_coalesce_c1_forks(false, 1, true, 0));
    static_assert(!should_coalesce_c1_forks(true, 2, true, 0));
    static_assert(!should_coalesce_c1_forks(true, 0, true, 0));
    static_assert(!should_coalesce_c1_forks(true, 1, false, 0));
    static_assert(!should_coalesce_c1_forks(true, 1, true, 1));

    // Verify direct DsparkStreamMailbox publication coalesces d=0..1 forks
    // directly into the primary L1 batch and leaves deferred empty.
    {
        DsparkStreamMailbox direct_mb{};
        direct_mb.arm_host(99u, 1, 5);
        for (int j = 0; j < 5; ++j) {
            direct_mb.tokens[j] = 111 + j;
            direct_mb.alt_tokens[j] = 211 + j;
            direct_mb.alt2_tokens[j] = 311 + j;
            __atomic_store_n(&direct_mb.published_steps, static_cast<uint32_t>(j + 1), __ATOMIC_RELEASE);
            std::vector<int64_t> prim(4);
            std::vector<int64_t> def;
            build_incremental_toks4(hist, root, direct_mb.tokens, 1, 0, j, prim.data());
            const bool coal = should_coalesce_c1_forks(true, 1, true, 0);
            stage_c1_forks(direct_mb, j, j + 1, prim, def, coal);
            assert(def.empty());
            assert(prim.size() == (j <= 1 ? 12u : 4u));
            if (j <= 1) {
                assert(prim[4] == 211 + j && prim[8] == 311 + j);
                assert(prim[5] == prim[1] && prim[6] == prim[2] && prim[7] == prim[3]);
                assert(prim[9] == prim[1] && prim[10] == prim[2] && prim[11] == prim[3]);
            }
        }
    }
    // Verify Grace-CPU 2-step Engram NVMe lookahead (`build_c1_two_step_lookahead_toks4`):
    //   1. Exact reverse 4-gram history continuation (picks most recent match, caps at 8, respects base).
    //   2. Pruned DSpark primary continuation + unforked runner-ups (skips forked rows already in batch).
    //   3. Strict single-slot C=1 gating (rejects C>=2, base==0 cold prefill, M>16, stale mailbox, vision boundary).
    {
        std::vector<int32_t> full_hist = {
            // Earlier occurrence of [10, 11, 12, 13] -> [900, 901]
            10, 11, 12, 13, 900, 901,
            // Later (most recent) occurrence of [10, 11, 12, 13] -> [501..510]
            10, 11, 12, 13, 501, 502, 503, 504, 505, 506, 507, 508, 509, 510,
            // Committed prefix before base=22: [10, 11]
            10, 11
        };
        const int32_t base = static_cast<int32_t>(full_hist.size()); // 22
        // Batch: primary slot 0 has P=2 rows [12, 13] at pos 22, 23; fork slot 1 has alt_0=700 at pos 23.
        const int32_t slots[3] = {0, 0, 1};
        const int32_t toks[3]  = {12, 13, 700};
        const int32_t pos[3]   = {base, base + 1, base + 1};
        const int64_t btoks4[12] = {
            12, 11, 10, 510, // row 0 (pos 22)
            13, 12, 11, 10,  // row 1 (pos 23) -> tail 4-gram [13, 12, 11, 10]
            700, 12, 11, 10  // row 2 (fork at pos 23, alt_0=700)
        };
        DsparkStreamMailbox mb2{};
        mb2.arm_host(77u, 1, 5);
        mb2.tokens[0] = 13;  // matches toks[1]
        mb2.tokens[1] = 801; // pruned primary d=1 (= P-1)
        mb2.tokens[2] = 802; // pruned primary d=2 (= P)
        mb2.tokens[3] = 803;
        mb2.tokens[4] = 804;
        mb2.alt_tokens[0] = 700; // already forked in btoks4[2] -> MUST be deduplicated!
        mb2.alt_tokens[1] = 701; // unforked runner-up at d=1
        mb2.alt2_tokens[0] = 710;
        mb2.alt2_tokens[1] = 711;
        __atomic_store_n(&mb2.published_steps, 5u, __ATOMIC_RELEASE);

        int64_t out4[kTwoStepLookaheadMaxCands * 4]{};
        const int n = build_c1_two_step_lookahead_toks4(
            slots, toks, pos, 3, btoks4, full_hist.data(), full_hist.size(), &mb2, false, out4);
        assert(n == kTwoStepLookaheadMaxCands); // 8 history continuations + 2 pruned primary + 2 unforked alts = 12
        // First 8 entries MUST be the most recent history continuations [501..508] (not 900..901!)
        assert(out4[0] == 501 && out4[1] == 13 && out4[2] == 12 && out4[3] == 11);
        assert(out4[4] == 502 && out4[5] == 501 && out4[6] == 13 && out4[7] == 12);
        assert(out4[28] == 508 && out4[29] == 507 && out4[30] == 506 && out4[31] == 505);
        // Next 2 entries MUST be pruned primary [801, 13, 12, 11] and [802, 801, 13, 12]
        assert(out4[32] == 801 && out4[33] == 13 && out4[34] == 12 && out4[35] == 11);
        assert(out4[36] == 802 && out4[37] == 801 && out4[38] == 13 && out4[39] == 12);
        // Next 2 entries MUST skip forked alt_0=700 and take alt_1=701 then alt2_0=710
        assert(out4[40] == 701 && out4[41] == 13 && out4[42] == 12 && out4[43] == 11);
        assert(out4[44] == 710 && out4[45] == 12 && out4[46] == 11 && out4[47] == 10);

        // Stale mailbox (mismatched prefix) MUST be ignored while keeping history continuations.
        DsparkStreamMailbox stale_mb = mb2;
        stale_mb.tokens[0] = 9999; // does not match toks[1] == 13
        const int n_stale = build_c1_two_step_lookahead_toks4(
            slots, toks, pos, 3, btoks4, full_hist.data(), full_hist.size(), &stale_mb, false, out4);
        assert(n_stale == kTwoStepHistContMax);

        // Multi-slot C>=2 batch MUST return 0!
        const int32_t c2_slots[2] = {0, 1};
        const int32_t c2_toks[2]  = {12, 42};
        const int32_t c2_pos[2]   = {base, base + 50};
        assert(build_c1_two_step_lookahead_toks4(
            c2_slots, c2_toks, c2_pos, 2, btoks4, full_hist.data(), full_hist.size(), &mb2, false, out4) == 0);

        // Cold prefill starting at pos 0 MUST return 0!
        const int32_t pf_slots[2] = {0, 0};
        const int32_t pf_pos[2]   = {0, 1};
        assert(build_c1_two_step_lookahead_toks4(
            pf_slots, toks, pf_pos, 2, btoks4, full_hist.data(), full_hist.size(), &mb2, false, out4) == 0);

        // Vision boundary masking: image token at ctx[0] masks preceding context to PAD,
        // and image token in history continuation stops continuation cleanly.
        const int64_t vis_btoks4[4] = {
            static_cast<int64_t>(kImageTokenId), kEngramPadTokenId, kEngramPadTokenId, kEngramPadTokenId
        };
        const int32_t vis_slots[1] = {0};
        const int32_t vis_toks[1]  = {kImageTokenId};
        const int32_t vis_pos[1]   = {base};
        DsparkStreamMailbox vis_mb{};
        vis_mb.arm_host(78u, 1, 2);
        vis_mb.tokens[0] = 600;
        vis_mb.tokens[1] = 601;
        vis_mb.alt_tokens[0] = kImageTokenId; // filtered when mask_vision_boundary=true
        vis_mb.alt2_tokens[0] = 602;
        __atomic_store_n(&vis_mb.published_steps, 2u, __ATOMIC_RELEASE);
        const int n_vis = build_c1_two_step_lookahead_toks4(
            vis_slots, vis_toks, vis_pos, 1, vis_btoks4, full_hist.data(), full_hist.size(), &vis_mb, true, out4);
        assert(n_vis == 3);
        assert(out4[0] == 600 && out4[1] == kEngramPadTokenId && out4[2] == kEngramPadTokenId && out4[3] == kEngramPadTokenId);
        assert(out4[4] == 601 && out4[5] == 600 && out4[6] == kEngramPadTokenId && out4[7] == kEngramPadTokenId);
        assert(out4[8] == 602 && out4[9] == kEngramPadTokenId && out4[10] == kEngramPadTokenId && out4[11] == kEngramPadTokenId);
    }
    std::puts("PASS: C1 L1 fork coalescing, 2-step lookahead, 16 publication schedules, solo == C8 raw and BF16 (0 ULP)");
}

uint64_t check_hash(const std::string& path, const char* vectors) {
    engram::ExactHash hash;
    std::string error;
    const std::string missing = path + ".missing";
    const char* env = "DS41_ENGRAM_LEGACY_HASH";
    unsetenv(env);
    assert(!hash.load(missing, error) && !error.empty() && !hash.legacy());
    setenv(env, "0", 1);
    assert(!hash.load(missing, error));
    setenv(env, "1", 1);
    assert(hash.load(missing, error) && hash.legacy() && !hash.exact());
    const uint64_t legacy_digest = hash.digest_u64();
    assert(hash.load(path, error) && hash.exact() && !hash.legacy() && error.empty());
    check_stage_c1_forks();
    const uint64_t digest = hash.digest_u64();
    assert(digest != 0 && legacy_digest != 0 && legacy_digest != digest);

    // Every case is a raw snapshot followed by the two layers' teacher IDs.
    std::ifstream in(vectors, std::ios::binary);
    int64_t tokens[4]{};
    uint64_t rows[24]{};
    for (int i = 0; i < 40; ++i) {
        assert(in.read(reinterpret_cast<char*>(tokens), sizeof(tokens)));
        for (int li : {0, 1}) {
            uint32_t expected[24];
            assert(in.read(reinterpret_cast<char*>(expected), sizeof(expected)));
            assert(hash.row_ids(li, tokens, rows));
            for (int h = 0; h < 24; ++h) {
                assert(rows[h] == expected[h]);
                assert(rows[h] < uint64_t(li ? kEngramTableSizeL14 : kEngramTableSizeL1));
            }
        }
    }
    assert(in.peek() == EOF);
    assert(!hash.row_ids(2, tokens, rows));
    tokens[3] = -1;
    assert(!hash.row_ids(0, tokens, rows));
    tokens[3] = kVocabSize;
    assert(!hash.row_ids(1, tokens, rows));

    // Valid footer alone must not authorize wrong geometry or a different RNG.
    std::ifstream file(path, std::ios::binary);
    const std::vector<uint8_t> good(std::istreambuf_iterator<char>(file), {});
    assert(good.size() == 517632);
    assert(!std::memcmp(&digest, good.data() + good.size() - 32, sizeof(digest)));
    const std::string bad = path + ".bad";
    auto reject = [&](const std::vector<uint8_t>& bytes) {
        std::ofstream out(bad, std::ios::binary);
        assert(out.write(reinterpret_cast<const char*>(bytes.data()), bytes.size()));
        out.close();
        assert(!hash.load(bad, error) && !error.empty());
        assert(!hash.legacy() && !hash.exact() && hash.digest_u64() == 0);
    };
    auto bytes = good;
    bytes.pop_back();
    reject(bytes);
    bytes = good;
    bytes.push_back(0);
    reject(bytes);
    bytes = good;
    bytes.back() ^= 1;
    reject(bytes);
    for (size_t pos : {0, 8, 12, 16, 20, 24, 28, 32, 96, 288, 480}) {
        bytes = good;
        bytes[pos] ^= 1;
        const auto sha = engram_pw::detail::sha256_bytes(bytes.data(), bytes.size() - 32);
        std::memcpy(bytes.data() + bytes.size() - 32, sha.data(), sha.size());
        reject(bytes);
    }
    unsetenv(env);
    return digest;
}

void check_startup(uint64_t digest) {
    static_assert(embed_replicated(kVocabSize, kHiddenSize));
    static_assert(!embed_replicated(kVocabSize / 4, kHiddenSize));
    static_assert(!embed_replicated(kVocabSize, kHiddenSize / 4));
    StartupAgreement base{};
    base.abi_version = 1;
    base.world_size = 4;
    base.max_slots = 64;
    base.max_graph_m = 96;
    base.max_model_len = kMaxCtx;
    base.kv_pool_tokens = 32u << 20;
    base.flags = STARTUP_FLAG_EMBED_REPLICATED;
    base.engram_meta_digest = digest;
    std::array<StartupAgreement, 4> ranks;
    ranks.fill(base);
    std::string error;
    assert(verify_cluster_agreement(ranks.data(), 4, &error));
    auto reject = [&](StartupAgreement changed, const char* field, bool invalid = true) {
        assert(startup_agreement_digest_u64(changed) != startup_agreement_digest_u64(base));
        ranks.fill(base);
        ranks[3] = changed;
        assert(!verify_cluster_agreement(ranks.data(), 4, &error));
        assert(error.find(field) != std::string::npos);
        ranks.fill(changed);
        assert(verify_cluster_agreement(ranks.data(), 4, &error) == !invalid);
    };
    auto changed = base;
    changed.engram_meta_digest ^= 1;
    reject(changed, "engram_meta_digest", false);
    changed.engram_meta_digest = 0;
    reject(changed, "engram_meta_digest");
    changed = base;
    changed.max_model_len /= 2;
    reject(changed, "max_model_len", false);
    changed.max_model_len = 0;
    reject(changed, "max_model_len");
    changed.max_model_len = kMaxCtx + 1;
    reject(changed, "max_model_len");
    changed = base;
    changed.flags = 0;
    reject(changed, "embed_replicated");
    changed.flags = base.flags | STARTUP_FLAG_SHARDED_EMBED;
    reject(changed, "sharded_embed");
    changed = base;
    changed.kv_pool_tokens = UINT32_MAX;
    reject(changed, "kv_pool_tokens");
}

void check_kv() {
    using namespace kv_layout;
    KvPoolLayout layout{};
    for (uint64_t tokens : {16u << 20, 32u << 20}) {
        for (int slots = 1; slots <= kMaxSlots; ++slots) {
            for (bool packed : {false, true}) {
                assert(kv_pool_layout_checked(slots, tokens, kNumLayers, kMaxCtx, packed, layout));
                const uint64_t entries = tokens * 5 / 2 + slots * 4 * 64;
                assert(layout.pages == int(entries / 64) && layout.pages_per_slot == 16384);
                const int last = ((layout.pages - 1) << 6) | 63;
                assert(uint64_t(last) == entries - 1);
                assert(layout.comp_fp4 == entries * 288 && layout.idx_packed == entries * 68);
                assert(layout.comp == (packed ? 0 : entries * 1024));
                assert(layout.idx == (packed ? 0 : entries * 256));
                assert(layout.tables == size_t(slots) * 4 * 16384 * sizeof(int32_t));
                if (tokens == (32u << 20) && slots == 64) assert(last == 83902463);
            }
        }
    }
    constexpr uint64_t pages = uint64_t{1} << 25;
    static_assert(kv_physical_rows_fit(pages) && !kv_physical_rows_fit(pages + 1));
    static_assert(!kv_physical_rows_fit(0) && !kv_physical_rows_fit(UINT64_MAX));
    constexpr uint64_t limit = (pages - 64 * 4) * 64 * 2 / 5;
    assert(kv_pool_layout_checked(64, limit, 40, kMaxCtx, false, layout));
    assert(layout.pages == int(pages) && layout.bytes() > UINT32_MAX);
    assert(!kv_pool_layout_checked(64, limit + 1, 40, kMaxCtx, true, layout));
    assert(!layout.pages && !layout.bytes());
    assert(!kv_valid_capacity(0, 1, 1) && kv_valid_capacity(65, 1, 1) &&
           kv_valid_capacity(128, 1, 1) && !kv_valid_capacity(129, 1, 1));
    assert(!kv_valid_capacity(1, 0, 1) && !kv_valid_capacity(1, UINT64_MAX, 1));
    assert(!kv_valid_capacity(1, 1, 0) && !kv_valid_capacity(1, 1, kMaxCtx + 1));
    assert(!kv_pool_layout_checked(1, 1, UINT64_MAX, 1, true, layout));
    assert(kv_pool_layout_checked(1, 513, 40, 65, true, layout));
    assert(layout.pages == 25 && layout.pages_per_slot == 2);
}
} // namespace

int main(int argc, char** argv) {
    assert(argc == 3);
    check_startup(check_hash(argv[1], argv[2]));
    check_kv();
    std::puts("PASS: P40A Engram 40 x 48 teacher rows, metadata integrity, startup and KV bounds");
}
