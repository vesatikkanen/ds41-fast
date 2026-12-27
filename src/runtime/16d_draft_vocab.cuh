// The Markov rows and scales of a smaller draft vocabulary side by side (DS41_DRAFT_VOCAB). Idea and policy:
// include/ds41_draft_vocab.hpp. The 4-bit plane is not copied, it starts with these rows (LmHeadG16View::row_ids).
// tests/test_draft_vocab_gpu.cu checks and times both.
namespace dvoc {

using ds41::draft_vocab::Tables;

__global__ void dvoc_gather_kernel(
    const uint4* __restrict__ mk_w, const float* __restrict__ mk_sc, const float* __restrict__ row_scale,
    const int32_t* __restrict__ row_ids, int rows, int mk_units, uint4* __restrict__ out_mk_w, float* __restrict__ out_mk_sc,
    float* __restrict__ out_row_scale
) {
    for (int row = blockIdx.x; row < rows; row += gridDim.x) {
        const int id = row_ids[row];
        for (int u = threadIdx.x; u < mk_units; u += blockDim.x) {
            out_mk_w[static_cast<size_t>(row) * mk_units + u] = mk_w[static_cast<size_t>(id) * mk_units + u];
        }
        if (threadIdx.x == 0) {
            out_mk_sc[row]     = mk_sc[id];
            out_row_scale[row] = row_scale[id];
        }
    }
}

// Allocates and fills `out` with the rows row_ids[0..rows). The sources stay as they are.
inline cudaError_t build(
    Tables& out, int rows, const int32_t* row_ids, const int8_t* mk_w, const float* mk_sc, const float* row_scale, int D_mk,
    cudaStream_t stream
) {
    if (out.block != nullptr || rows <= 0 || D_mk < 16 || D_mk % 16 != 0 || !row_ids || !mk_w || !mk_sc || !row_scale) {
        return cudaErrorInvalidValue;
    }
    uint8_t* block = nullptr;
    cudaError_t st = cudaMalloc(&block, Tables::bytes(rows, D_mk));
    if (st != cudaSuccess) {
        (void)cudaGetLastError(); // the caller goes on without these tables, nobody else shall find this error
        return st;
    }
    auto* sc = reinterpret_cast<float*>(block + static_cast<size_t>(rows) * D_mk);
    dvoc_gather_kernel<<<1024, 32, 0, stream>>>(reinterpret_cast<const uint4*>(mk_w), mk_sc, row_scale, row_ids, rows, D_mk / 16,
                                                reinterpret_cast<uint4*>(block), sc, sc + rows);
    st = cudaGetLastError();
    if (st == cudaSuccess) st = cudaStreamSynchronize(stream);
    if (st != cudaSuccess) {
        (void)cudaFree(block);
        return st;
    }
    out = {block, reinterpret_cast<const int8_t*>(block), sc, sc + rows, rows};
    return cudaSuccess;
}

} // namespace dvoc
