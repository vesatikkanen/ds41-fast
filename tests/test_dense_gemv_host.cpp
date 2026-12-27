#include "ds41_decode_fused.cuh"
#include "ds41_longctx_decode.hpp"

#include <array>
#include <cassert>
#include <cstdio>

namespace ds41::kv_search {
constexpr int kMaxRows = longctx::kSearchRows;
#include "kv_search_front.inc"

struct Fields {
#include "kv_search_layout.inc"
};
static_assert(offsetof(Fields, prefill_indexer_q8_) == sizeof(int));
static_assert(offsetof(Fields, d_tp4_idx_local_val_) == 8);
static_assert(sizeof(Fields::kv_search_mode_) == 1);

void test_agreement() {
    alignas(32) uint8_t buf[96]{};
    struct Layer {
        struct { int cols; const uint8_t *weight, *scale; } idx_wq_b;
        struct { int dtype; const void* data; } idx_weights_proj;
    };
    struct Weights {
        Layer first, last;
        bool has_layer(int l) const { return l == 2 || l == 36; }
        const Layer& layer(int l) const { return l == 2 ? first : last; }
    };
    const Layer aligned{{kQLoraRank, buf, buf}, {pack::DTYPE_BF16, buf}};
    Weights weights{aligned, aligned};
    const auto* weights_ = &weights;
    const auto *d_act_fp8_ = buf, *d_act_scale_ = buf, *d_x_norm_ = buf;
    struct Pool { const void* d_idx_k_packed_pool() const { return this; } } kv_pool_;
    const auto* d_iq_packed_ = buf;
    bool longctx_on = true, decode_fused_ = true, tc_decode_gemv_ = true;
    const auto env_longctx_opt = [&] { return longctx_on; };
    int batch_invariant_exact_ = 1;
    auto digest = [&](unsigned kv_search_mode_) {
        uint64_t h = 0;
        auto mix = [](uint64_t, uint64_t mask) { return mask; };
#include "kv_search_agree.inc"
        return h;
    };
    const auto mode = decode_fused::parse_dense_load(std::getenv("DS41_P41B_DENSE"));
    const bool wide = mode == decode_fused::DenseLoad::Wide;
    constexpr uint64_t first = 1ULL << 2, last = 1ULL << 36;
    assert(digest(0) == 0);
    for (unsigned mode : {1u, 2u, 3u}) {
        weights.last.idx_wq_b.weight = buf + 32;
        assert(digest(mode) == (wide ? first | last : 0));
        weights.last.idx_wq_b.weight = buf + 16;
        assert(digest(mode) == (wide ? first : 0));
    }
    weights.last = aligned;
    weights.first.idx_weights_proj.data = buf + 8;
    assert(digest(3) == (wide ? last : 0));
    weights.first = aligned;
    d_act_scale_ = buf + 4;
    assert(digest(3) == 0);
    d_act_scale_ = buf;
    longctx_on = false;
    assert(digest(3) == 0);
    longctx_on = true;
    batch_invariant_exact_ = 0;
    assert(digest(3) == 0);
}
} // namespace ds41::kv_search

namespace {
using namespace ds41::decode_fused;
using ds41::sharded::dense_vector_col;

void test_dispatch() {
    constexpr auto base = DenseLoad::P12, wide = DenseLoad::Wide, async = DenseLoad::Async;
    static_assert(parse_dense_load(nullptr) == wide && parse_dense_load("") == wide);
    static_assert(parse_dense_load("0") == base && parse_dense_load("1") == async);
    static_assert(parse_dense_load("2") == wide && parse_dense_load("21") == base);
    static_assert(parse_dense_load("-1") == base && parse_dense_load("3") == base);

    for (int m = 0; m <= 128; ++m) {
        const bool small = 1 <= m && m <= 8;
        for (int k : {1280, 4096, 5120}) {
            const int step = k == 1280 ? 8 : 16;
            for (auto mode : {base, async, wide}) {
                assert(dense_load_for(mode, m, k, step, 16, 32, 8) == (small ? mode : base));
                assert(dense_load_for(mode, m, k, step, 16, 48, 8) ==
                       (small && mode != base ? async : base));
                assert(dense_load_for(mode, m, k, step, 16, 40, 8) == base);
                assert(dense_load_for(mode, m, k, step, 8, 32, 8) == base);
                assert(dense_load_for(mode, m, k, step, 16, 32, 4) == base);
                assert(dense_load_for(mode, m, k - 32, step, 16, 32, 8) == base);
            }
        }
    }
    assert(dense_load_for(wide, 6, 0, 8, 16, 32, 8) == base);
    assert(dense_load_for(wide, 6, 1280, 0, 16, 32, 8) == base);
    assert(dense_load_for(wide, 6, 1280, 16, 16, 32, 8) == base);
    alignas(32) uint8_t buffers[128]{};
    auto pair = [&](int off, int sc) {
        return dense_load_for_buffers(wide, 6, 5120, 16, buffers + 16, buffers + 8,
                                      buffers, buffers + 24, buffers + off, buffers + sc);
    };
    assert(pair(32, 8) == wide);
    assert(pair(48, 8) == async);
    assert(pair(32, 9) == base);
    assert(pair(40, 8) == base);
}

// Model the vector stores and the two m8n8 address groups independently.
// Each group of eight 16-byte requests must cover all 32 banks exactly once.
void test_tile(int rows, int step, bool wide) {
    std::array<int, 32 * 32> shared{};
    const int width = step * 2;
    const int halves = wide ? 2 : 1;
    const int vectors = width / halves;
    for (int u = 0; u < rows * vectors; u += 8) {
        for (int h = 0; h < halves; ++h) {
            unsigned mask = 0;
            for (int i = 0; i < 8; ++i) {
                const int r = (u + i) / vectors, c = ((u + i) % vectors) * halves + h;
                const int dest = dense_vector_col(r, c, wide);
                assert(dest >= 0 && dest < width);
                assert(!shared[r * width + dest]);
                shared[r * width + dest] = r * width + c + 1;
                mask |= 1u << (dest & 7);
            }
            assert(mask == 255u);
        }
    }
    for (int warp = 0; warp < rows / 8; ++warp) {
        for (int k = 0; k < step; ++k) {
            for (int half = 0; half < 2; ++half) {
                unsigned mask = 0;
                for (int i = 0; i < 8; ++i) {
                    const int lane = half * 8 + i;
                    const int r = warp * 8 + (lane & 7);
                    const int col = dense_vector_col(r, k * 2 + (lane >> 3), wide);
                    mask |= 1u << (col & 7);
                    assert(shared[r * width + col] == r * width + k * 2 + half + 1);
                }
                assert(mask == 255u);
            }
        }
    }
}
} // namespace

int main() {
    test_dispatch();
    ds41::kv_search::test_agreement();
    for (int rows : {8, 32})
        for (int step : {8, 16})
            for (bool wide : {false, true}) test_tile(rows, step, wide);
    std::puts("Pass 41B dense GEMV dispatch, alignment and shared tile mapping passed");
}
