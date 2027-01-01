#pragma once

#include "ds41_decode_graph.hpp"
#include "ds41_router_guard.cuh"

namespace ds41::longctx {
using ds41::runtime::IdxSplit;

// The cuts come from the local slab, including on graph replay. Send only
// the ordered key IDs and the count. Zero unused words and empty rows.
static __global__ void idx_split_pack_kernel(const int32_t* __restrict__ top, const int32_t* __restrict__ counts,
                                             const int32_t* __restrict__ cuts, int rank, int32_t* __restrict__ packet) {
    const int j = static_cast<int>(blockIdx.x);
    const int row = cuts[rank] + j;
    const int n = row < cuts[rank + 1] ? counts[row] : 0;
    int32_t* out = packet + j * IdxSplit::words;
    for (int k = threadIdx.x; k < IdxSplit::words; k += blockDim.x)
        out[k] = k < n ? top[row * kIndexTopK + k] : k == kIndexTopK ? n : 0;
}

static __global__ void idx_split_unpack_kernel(const int32_t* __restrict__ packets, const int32_t* __restrict__ positions,
                                               int ratio,
                                               int32_t* __restrict__ top, int32_t* __restrict__ counts) {
    const int j = static_cast<int>(blockIdx.x), rank = static_cast<int>(blockIdx.y);
    const auto* cuts = positions + IdxSplit::cuts;
    const int row = cuts[rank] + j;
    if (row >= cuts[rank + 1]) return;
    // If the ring already latched an async fault (e.g., timeout skipping RX write),
    // do not consume stale valid keys from an earlier layer; preserve the fault code.
    const bool ring_bad = (threadIdx.x == 0) && ds41::router_guard::ring_faulted();
    if (__syncthreads_or(ring_bad)) {
        if (threadIdx.x == 0) counts[row] = 0;
        return;
    }
    const int32_t* in = packets + (rank * gridDim.x + j) * IdxSplit::words;
    const int n = in[kIndexTopK];
    // A failed ring can leave old scratch in the receive buffer. Never
    // use its words as page indices without checking the local row length.
    const int len = (positions[row] + 1) / ratio;
    bool bad = n < 0 || n > kIndexTopK || n > len;
    for (int k = threadIdx.x; k < kIndexTopK; k += blockDim.x) {
        if (k < n) {
            const int key = in[k];
            bad |= key < 0 || key >= len;
            top[row * kIndexTopK + k] = key;
        }
    }
    const int invalid = __syncthreads_or(bad);
    if (threadIdx.x == 0) {
        if (invalid) ds41::router_guard::report_ring_row();
        counts[row] = invalid ? 0 : n;
    }
}

template<class Gather>
inline bool launch_idx_split_exchange(const IdxSplit& plan, int32_t* top, int32_t* counts,
                                      const int32_t* positions, int ratio, int32_t* scratch, cudaStream_t stream, const Gather& gather) {
    const int cap = plan.cap();
    int32_t* gathered = scratch + cap * IdxSplit::words;
    idx_split_pack_kernel<<<cap, 256, 0, stream>>>(top, counts, positions + IdxSplit::cuts, plan.rank, scratch);
    if (cudaPeekAtLastError() != cudaSuccess || !gather(scratch, gathered, plan.bytes(), stream)) return false;
    idx_split_unpack_kernel<<<dim3(cap, plan.world), 256, 0, stream>>>(gathered, positions, ratio, top, counts);
    return cudaPeekAtLastError() == cudaSuccess;
}
} // namespace ds41::longctx
