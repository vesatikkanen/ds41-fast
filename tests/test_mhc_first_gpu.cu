// make test-mhc-first-gpu (GB10). Compare all 24 FP32 outputs bitwise,
// including an incomplete final build chunk, repeated IDs and the ID 0 fallback.
#include "ds41_tp4_runtime.hpp"
#include "ds41_cuda_primitives.cuh"
#include "ds41_glp.hpp"
#include "ds41_mhc_behind_ar.hpp"
#include "ds41_mhc_sharded.hpp"
#include "ds41_pack.h"
#include "ds41_gpu_direct_ring.hpp"
#include "ds41_wormhole_roce.cuh"
#include "ds41_prefill_mhc_direct_ag.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cublasLt.h>
#include <math_constants.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <random>
#include <sstream>
#include <unordered_map>
#include <vector>
#if defined(__linux__)
#include <dlfcn.h>
#endif

namespace ds41::runtime {
namespace {
#define DS41_TP4_RUNTIME_TU 1
#include "src/runtime/01_device_primitives.cuh"
#include "src/runtime/03_device_mem_mma.cuh"
#include "ds41_prefill_opt.cuh"
#include "ds41_prefill_mhc_opt.cuh"
#include "ds41_mhc_prefill_premix.cuh"
#include "src/runtime/05_embed_mhc.cuh"
#undef DS41_TP4_RUNTIME_TU
} // namespace

namespace {
void check(cudaError_t err) {
    if (err != cudaSuccess) {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(err));
        std::exit(1);
    }
}

template <class T>
T* alloc(size_t count) {
    T* p = nullptr;
    check(cudaMallocManaged(&p, sizeof(T) * count));
    return p;
}

int test_first_mhc() {
    constexpr int H = kHiddenSize, V = 259, M = 128;
    constexpr auto fp = ds41::pack::DTYPE_F32;
    constexpr auto bf = ds41::pack::DTYPE_BF16;
    auto* embed = alloc<__nv_bfloat16>(V * H);
    auto* h4 = alloc<__nv_bfloat16>(M * 4 * H);
    auto* fn = alloc<float>(24 * 4 * H);
    auto* scale = alloc<float>(3);
    auto* base = alloc<float>(24);
    auto* scratch = alloc<float>(M * 24 * 40);
    auto* ctr = alloc<uint32_t>(32);
    auto* rsqrt = alloc<float>(M);
    auto* pm = alloc<float>(M * 4);
    auto* first = alloc<float>(V * 24);
    auto* ref = alloc<float>(M * 24);
    auto* got = alloc<float>(M * 24);
    auto* ids = alloc<int32_t>(M);
    auto* topk = alloc<int32_t>(M);
    auto* cand = alloc<int32_t>(M);
    std::mt19937 rng(41);
    std::uniform_real_distribution<float> dist(-1.f, 1.f);
    for (int i = 0; i < V * H; ++i) embed[i] = __float2bfloat16(dist(rng));
    for (int i = 0; i < 24 * 4 * H; ++i) fn[i] = dist(rng) * 0.01f;
    for (int i = 0; i < 3; ++i) scale[i] = dist(rng);
    for (int i = 0; i < 24; ++i) base[i] = dist(rng);
    check(cudaMemset(ctr, 0, 32 * sizeof(uint32_t)));
    check(rt_build_first_mhc(embed, V, M, fn, scale, base, h4, pm, rsqrt,
                             scratch, ctr, first, nullptr));
    check(cudaDeviceSynchronize());

    for (int n : {1, 6, 8, 16, 65, 127, 128}) {
        for (int i = 0; i < n; ++i) ids[i] = (i % 7 == 0) ? V - 1 : int(rng() % V);
        if (n > 2) { ids[1] = -1; ids[2] = V; }
        const dim3 grid(H / 256, n);
        rt_embed_mhc_init_kernel<<<grid, 256>>>(ids, embed, bf, h4, pm, n, H, V);
        rt_mhc_rsqrt_kernel<<<n, 256>>>(h4, rsqrt, n, 4 * H, kRmsNormEps);
        if (n <= 16) {
            rt_mhc_project_hilo_tc_split40_kernel<1, true><<<dim3(3, 1, 40), 128>>>(
                h4, fn, scratch, n, H, ctr, rsqrt, scale, fp, base, fp, ref, ref + 4*n, ref + 8*n);
        } else {
            rt_mhc_project_hilo_tc_split40_kernel<8, true><<<dim3(3, 1, 40), 256>>>(
                h4, fn, scratch, n, H, ctr, rsqrt, scale, fp, base, fp, ref, ref + 4*n, ref + 8*n);
        }
        check(cudaMemset(got, 0xff, 24 * M * sizeof(float)));
        check(cudaMemset(pm, 0xff, 4 * M * sizeof(float)));
        check(cudaMemset(topk, 0xff, M * sizeof(int32_t)));
        check(cudaMemset(cand, 0xff, M * sizeof(int32_t)));
        rt_embed_mhc_init_kernel<true><<<grid, 256>>>(
            ids, embed, bf, h4, pm, n, H, V, topk, cand, first, got, got + 4*n, got + 8*n);
        check(cudaGetLastError());
        check(cudaDeviceSynchronize());
        if (std::memcmp(ref, got, 24 * n * sizeof(float)) != 0 || *ctr != 0) {
            std::fprintf(stderr, "first mHC mismatch at M=%d\n", n);
            return 1;
        }
        for (int i = 0; i < n; ++i) {
            if (topk[i] || cand[i]) return 1;
            for (int j = 0; j < 4; ++j) if (pm[4*i+j] != float(j == 0)) return 1;
        }
    }
    void* buffers[] = {embed, h4, fn, scale, base, scratch, ctr, rsqrt, pm,
                       first, ref, got, ids, topk, cand};
    for (void* p : buffers) check(cudaFree(p));
    std::puts("PASS: DS41_MHC_FIRST, split-40 pre/post/comb bitwise equal");
    return 0;
}
} // namespace
} // namespace ds41::runtime

int main() { return ds41::runtime::test_first_mhc(); }
