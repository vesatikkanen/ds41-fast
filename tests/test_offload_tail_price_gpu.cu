// Compare the split MoE combine before and after the row budget shortens four drafts.
#include "ds41_tp2_split_moe.cuh"
#include "ds41_dspark_adapt_blk.hpp"
#include "ds41_offload_step_price.hpp"
#include "ds41_profiled_budget.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace sp = ds41::tp2_split_moe;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "%d: %s\n", __LINE__, #x); std::exit(1); } } while (0)

int main() {
    constexpr int H = ds41::kHiddenSize, K = sp::kTp2TopK;
    ds41::profiled_budget::CostTable cost;
    cost.scale(ds41::tp3_cost::offload_scale_for_p_cold(1, 0.06));
    const std::vector<std::vector<float>> surv{
        {0.74f, 0.73f}, {0.99f, 0.9801f}, {0.99f, 0.94f, 0.74f}, {0.99f}};
    const auto old = ds41::profiled_budget::plan(surv, 5, 12, 150.0f, 1, cost);
    CHECK(old.rows == 12);
    const int n = old.rows * H;
    std::vector<float> shared(n), partials(n * K), ref(n);
    std::mt19937 rng(7);
    for (auto* v : {&shared, &partials}) {
        for (auto& f : *v) f = std::uniform_real_distribution<float>(-5.0f, 5.0f)(rng);
    }
    sp::canonical_combine_f32_host(shared.data(), partials.data(), ref.data(), old.rows, H);
    float* buf = nullptr;
    cudaStream_t stream;
    CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) == cudaSuccess);
    CHECK(cudaMalloc(&buf, (K + 2) * n * sizeof(float)) == cudaSuccess);
    auto run = [&](const std::vector<int>& rows) {
        const int m = static_cast<int>(rows.size());
        std::vector<float> sh(m * H), part(m * H * K), out(m * H);
        for (int i = 0; i < m; ++i) {
            std::memcpy(&sh[i * H], &shared[rows[i] * H], H * sizeof(float));
            std::memcpy(&part[i * H * K], &partials[rows[i] * H * K], H * K * sizeof(float));
        }
        CHECK(cudaMemcpyAsync(buf, sh.data(), sh.size() * sizeof(float), cudaMemcpyHostToDevice, stream) == cudaSuccess);
        CHECK(cudaMemcpyAsync(buf + n, part.data(), part.size() * sizeof(float), cudaMemcpyHostToDevice, stream) == cudaSuccess);
        CHECK(sp::launch_tp2_canonical_combine_f32(buf, buf + n, buf + (K + 1) * n, m, H, stream) == cudaSuccess);
        CHECK(cudaMemcpyAsync(out.data(), buf + (K + 1) * n, out.size() * sizeof(float), cudaMemcpyDeviceToHost, stream) == cudaSuccess);
        CHECK(cudaStreamSynchronize(stream) == cudaSuccess);
        return out;
    };
    std::vector<int> all;
    for (int i = 0; i < old.rows; ++i) all.push_back(i);
    const auto base = run(all);
    CHECK(std::memcmp(base.data(), ref.data(), n * sizeof(float)) == 0);
    for (double p : {0.04, 0.08, 0.12}) {
        std::vector<int> kept, deferred;
        int offset = 0;
        for (int i = 0; i < 4; ++i) {
            const int k = ds41::offload_price::tail_depth(old.drafts[i], p, i == 1, [&](int d) {
                return i == 1 ? ds41::adapt_blk::copy_survival(d, 8, 1.0, 0) : surv[i][d - 1];
            });
            for (int j = 0; j <= old.drafts[i]; ++j) (j <= k ? kept : deferred).push_back(offset++);
        }
        CHECK(kept.size() == (p < 0.06 ? 12u : p < 0.10 ? 10u : 8u));
        for (const auto* rows : {&kept, &deferred}) {
            if (rows->empty()) continue;
            auto got = run(*rows);
            const auto equal = [&] {
                for (size_t i = 0; i < rows->size(); ++i)
                    if (std::memcmp(&got[i * H], &base[(*rows)[i] * H], H * sizeof(float))) return false;
                return true;
            };
            CHECK(equal());
            reinterpret_cast<unsigned char*>(got.data())[0] ^= 1;
            CHECK(!equal());
        }
    }
    CHECK(cudaFree(buf) == cudaSuccess);
    CHECK(cudaStreamDestroy(stream) == cudaSuccess);
    std::puts("offload tail price: PASS");
}
