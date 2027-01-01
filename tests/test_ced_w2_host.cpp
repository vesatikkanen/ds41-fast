#include "ds41_ced_w2_tiled.cuh"
#include "ds41_prefill_cyclic4_ced.cuh"
#include "ds41_prefill_w2_l2reuse_plan.hpp"
#include <algorithm>
#include <cassert>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {
using namespace ds41;
using namespace ds41::ced_w2_p24b;

void policy() {
    for (const char* name : {"DS41_CED_P42D_FUSE_SHARED",
                             "DS41_CED_W2_P24B_MIN_M",
                             "DS41_CED_W2_P24B_MAX_M"}) unsetenv(name);
    assert(env_p42d_fuse_shared());
    assert(env_ced_w2_p24b_min_m() == 320 && env_ced_w2_p24b_max_m() == 1344);
    setenv("DS41_CED_P42D_FUSE_SHARED", "0", 1);
    assert(!env_p42d_fuse_shared());
    unsetenv("DS41_CED_P42D_FUSE_SHARED");
    assert(env_p42d_fuse_shared() && env_ced_w2_p24b_min_m() == 320);
    setenv("DS41_CED_P42D_FUSE_SHARED", "1", 1);
    assert(env_p42d_fuse_shared());
    setenv("DS41_CED_W2_P24B_MIN_M", "509", 1);
    assert(env_ced_w2_p24b_min_m() == 509);
    for (const char* v : {"319", "0", "-1", "320x", "9999999999999999999999"}) {
        setenv("DS41_CED_W2_P24B_MIN_M", v, 1);
        assert(env_ced_w2_p24b_min_m() == 577);
    }
    setenv("DS41_CED_W2_P24B_MIN_M", "320", 1);
    assert(env_ced_w2_p24b_min_m() == 320);
    auto eligible = [](int m, int width, int cap = 16384) {
        return should_use_ced_w2_direct_mr_p24b(m, kHiddenSize, 576, width, cap, true,
            env_ced_w2_p24b_min_m(), env_ced_w2_p24b_max_m());
    };
    assert(!eligible(319, 1024) && eligible(320, 1024) && !eligible(320, 1024, 319));
    assert(eligible(1344, 1024) && !eligible(1345, 1024) && !eligible(2056, 1024));
    assert(!eligible(509, 1280) && !eligible(382, 96) && !eligible(4096, 1024));
    // Default max_m=1344 covers CED L29..L36 (M=1271..382 -> 8 layers x 5 bands = 40 bands),
    // routing L20..L28 (M=2414..1398) to faster P24A M128.
    int default_saved = 0;
    for (int l = kNumEncoderLayers; l < kNumLayers; ++l) {
        const int m = cyclic4_ced::ced_compute_tail(l);
        const auto plan = prefill_p16b::plan_w2_direct_mr_bands(m, kHiddenSize, 12u << 20, 0, 0, 0, 4112-m);
        const bool on = plan.valid && eligible(m, plan.band_cols);
        assert(on == (m >= 320 && m <= 1344));
        if (on) default_saved += plan.num_bands;
    }
    assert(default_saved == 40);
    setenv("DS41_CED_W2_P24B_MAX_M", "4096", 1);
    assert(eligible(4096, 1024) && !eligible(4097, 1024));
    int saved = 0;
    for (int l = kNumEncoderLayers; l < kNumLayers; ++l) {
        const int m = cyclic4_ced::ced_compute_tail(l);
        const auto plan = prefill_p16b::plan_w2_direct_mr_bands(m, kHiddenSize, 12u << 20, 0, 0, 0, 4112-m);
        const bool on = plan.valid && eligible(m, plan.band_cols);
        assert(on == (l <= 36));
        if (on) saved += plan.num_bands;
        if (l == 35 || l == 36) {
            assert(m == (l == 35 ? 509 : 382));
            assert(cyclic4_ced::ced_win_tail(l) >= 500 && plan.q_rows == (m + 3) / 4);
        }
    }
    assert(saved == 85);
    unsetenv("DS41_CED_W2_P24B_MAX_M");
    auto can_fuse = [](bool in_band, bool external, int k, uintptr_t act, uintptr_t sc) {
        return prefill_p24a::can_use_w2_p24a_fused_shared(true, env_p42d_fuse_shared(),
            true, in_band, external, 0, 382, 5120, k, 5120, k, act, sc, 32, 2);
    };
    assert(can_fuse(true, false, 576, 16, 2));
    assert(!can_fuse(false, false, 576, 16, 2) && !can_fuse(true, true, 576, 16, 2));
    assert(!can_fuse(true, false, 512, 16, 2) && !can_fuse(true, false, 576, 17, 2));
    assert(!can_fuse(true, false, 576, 16, 1) && !can_fuse(true, false, 576, 0, 2));
}

void short_chunks() {
    using namespace cyclic4_ced;
    const char* name = "DS41_SHORT_PREFILL";
    unsetenv(name);
    assert(!short_mask(4));
    for (const char* v : {"", "0", "01", "8", "7x", "-1"}) {
        setenv(name, v, 1);
        assert(!short_mask(4));
    }
    for (int mask = 1; mask <= 7; ++mask) {
        const char v[] = {char('0' + mask), 0};
        setenv(name, v, 1);
        assert(!short_mask(1) && !short_mask(2) && !short_mask(3) && short_mask(4) == mask);
        for (int m = 1; m <= 2561; ++m) {
            const int want = m < 256 || m > 2560 ? 0 : m < 640 ? 3 : 6;
            assert(short_pass(mask, m, true, true, true) == (mask & want));
            assert(!short_pass(mask, m, false, true, true));
            assert(!short_pass(mask, m, true, false, true));
            assert(!short_pass(mask, m, true, true, false));
        }
    }
    unsetenv(name);
    for (int src : {20, 24, 28, 32, 36}) {
        const auto ready = [](int l) { return l <= 36; };
        for (int m = 256; m <= 2560; ++m) {
            bool whole = true;
            for (int l = src; l < src + 4; ++l)
                whole &= l < 37 && m <= 128 + 127 * (38 - l);
            assert(block_index_local(src, m, ready) == whole);
            for (int missing = src; missing < src + 4; ++missing)
                assert(!block_index_local(src, m, [=](int l) { return l != missing; }));
        }
    }
    // At 510 the input window still fits L35, but its queries have changed owners.
    assert(ced_win_tail(35) >= 510 && !block_index_local(32, 510, [](int) { return true; }));
    for (int m : {640, 641, 766, 767, 768, 769, 1000, 1344, 1345, 2000, 2559, 2560}) {
        auto p = prefill_p16b::plan_w2_direct_mr_bands(m, kHiddenSize, 12u << 20);
        assert(p.valid && p.num_bands == 5 && p.pad_zero_rows == 4 * p.q_rows - m);
        assert(should_use_ced_w2_direct_mr_p24b(m, kHiddenSize, 576, p.band_cols, 2560) == (m <= kP24bDefaultMaxM));
        assert(should_use_ced_w2_direct_mr_p24b(m, kHiddenSize, 576, p.band_cols, 2560, true, kLegacyMinM, 2560));
        auto matches = [&]() {
            for (int r = 0; r < 4; ++r) for (int t = 0; t < m; ++t) {
                const auto d = prefill_p16b::w2_direct_mr_map_token(t, r, p.q_rows, p.band_cols,
                    992, p.split_m_a, p.split_ma_sp, p.split_mb_sp, p.c4_trim_off);
                const int q = (m + 3) / 4;
                if (d.owner_rank != t / q || d.peer_k != (r ^ (t / q)) - 1 ||
                    d.elem_off + 32 != size_t(t % q + 1) * 1024) return false;
            }
            return true;
        };
        assert(matches());
        p.c4_trim_off = 0;
        assert(!matches());
    }
}

void mode1() {
    unsetenv("DS41_PP_M1_P24B");
    assert(!env_m1_p24b());
    setenv("DS41_PP_M1_P24B", "0", 1);
    assert(!env_m1_p24b());
    setenv("DS41_PP_M1_P24B", "1", 1);
    assert(env_m1_p24b());
    constexpr int ma = 2048;
    for (int m : {4095, 4096, 4097, 4608, 4609}) for (int bands : {4, 5, 10, 20}) {
        const auto p = prefill_p16b::plan_w2_direct_mr_bands(m, kHiddenSize, 12u << 20, ma, m - ma, bands);
        assert(p.valid && p.num_bands == bands);
        auto eligible = [&](bool on, bool res, int k = 576) {
            return should_use_m1_p24b(on, res, m, kHiddenSize, k, 16384, p);
        };
        assert(!eligible(false, false) && !eligible(true, true) && !eligible(true, false, 512));
        assert(eligible(env_m1_p24b(), false) == (m <= 4608 && bands >= 5));
        if (!eligible(true, false)) continue;
        for (int self = 0; self < 4; ++self) for (int t = 0; t < m; ++t) {
            const int stride = t < ma ? ma / 4 : (m - ma + 3) / 4;
            const int i = t < ma ? t : t - ma;
            const int row = (t < ma ? 0 : ma / 4) + i % stride;
            const auto d = prefill_p16b::w2_direct_mr_map_token(t, self, p.q_rows, p.band_cols,
                p.band_cols - 32, p.split_m_a, p.split_ma_sp, p.split_mb_sp, -1);
            assert(d.owner_rank == i / stride && d.peer_k == (self ^ (i / stride)) - 1);
            assert(d.local_row == row && d.elem_off + 32 == size_t(row + 1) * p.band_cols);
            assert(d.elem_off + 32 <= p.q_elems);
        }
    }
    unsetenv("DS41_PP_M1_P24B");
}

// Check every possible expert count, including partial M16 and M32 fragments.
void coverage() {
    for (int m = 1; m <= 4096; ++m) {
        for (bool pair : {false, true}) {
            const int stride = task_rows(pair);
            const int span = pair ? 64 : 32;
            int visited = 0, tasks = 0;
            for (int first = 0; first < m; first += stride) {
                ++tasks;
                const int end = task_end(first, m, span);
                for (int off = first; off < end; off += kP24bMTile) {
                    assert(visited == off);
                    visited += std::min(kP24bMTile, m - off);
                }
            }
            assert(visited == m && tasks == (m + span - 1) / span);
        }
    }
}

// One N panel. Token ordering differs between experts and two experts see all tokens.
// Cancellation makes even a single swapped FP32 addition observable.
void schedule(int m) {
    std::vector<std::vector<int>> rows(kNumRoutedExperts);
    for (int t = 0; t < m; ++t) {
        rows[0].push_back(t);
        rows[1].push_back(m - 1 - t);
        for (int s = 2; s < kTopK; ++s) rows[2 + (t % 94) * 4 + s - 2].push_back(t);
    }
    const float terms[] = {16777216.f, -16777216.f, 1.f, -0.5f, 0.125f, -0.25f};
    std::vector<float> ref(m);
    for (int t = 0; t < m; ++t) {
        ref[t] = float(t % 13) / 16;
        for (float term : terms) ref[t] += term;
    }
    for (bool fused : {false, true}) {
        std::vector<uint32_t> tickets(m);
        std::vector<float> acc(m);
        std::vector<int> slots(m);
        for (int r = 0; r < m; r += kSharedRows) {
            for (int t = r; t < std::min(m, r + kSharedRows); ++t) {
                acc[t] = float(t % 13) / 16;
                if (fused) tickets[t] = 1;
            }
        }
        for (const auto& expert : rows) {
            const int count = int(expert.size());
            for (int first = 0; first < count; first += task_rows(true)) {
                for (int off = first; off < task_end(first, count, 64); off += 32) {
                    for (int j = off; j < std::min(count, off + 32); ++j) {
                        const int t = expert[j], s = slots[t]++;
                        assert(s < kTopK && tickets[t] == ticket_before(s, fused));
                        acc[t] += terms[s];
                        tickets[t] = ticket_after(s, fused);
                    }
                }
            }
        }
        for (int t = 0; t < m; ++t) assert(slots[t] == kTopK && tickets[t] == 0);
        assert(std::memcmp(acc.data(), ref.data(), m * sizeof(float)) == 0);
    }
}
} // namespace

int main() {
    short_chunks();
    policy();
    mode1();
    coverage();
    for (int m : {320, 321, 382, 509, 576, 577, 636, 1025, 2414, 2560, 4096}) schedule(m);
    std::puts("PASS P42D CED policy, M32 coverage, ticket reset and FP32 ordering model");
}
