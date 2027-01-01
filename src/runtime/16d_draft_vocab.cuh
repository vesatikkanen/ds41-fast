// The Markov rows and scales of a smaller draft vocabulary side by side (DS41_DRAFT_VOCAB). Idea and policy:
// include/ds41_draft_vocab.hpp. The 4-bit plane is not copied, it starts with these rows (LmHeadG16View::row_ids). With
// three and four nodes the rows of the INT8 draft head get copies as well (build_packed).
// tests/test_draft_vocab_gpu.cu checks and times both.
namespace dvoc {

using ds41::draft_vocab::PackedTables;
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

__global__ void dvoc_gather_head_kernel(
    const uint4* __restrict__ w, const int32_t* __restrict__ row_ids, int rows, int units, uint4* __restrict__ out
) {
    for (int row = blockIdx.x; row < rows; row += gridDim.x) {
        const uint4* from = w + static_cast<size_t>(row_ids[row]) * units;
        uint4* to = out + static_cast<size_t>(row) * units;
        for (int u = threadIdx.x; u < units; u += blockDim.x) to[u] = from[u];
    }
}

inline void release(Tables& t, PackedTables& p) {
    for (const void* q : {static_cast<const void*>(t.block), static_cast<const void*>(p.row_ids), static_cast<const void*>(p.w_int8),
                          static_cast<const void*>(p.packed7.draft5), static_cast<const void*>(p.packed7.tiles)}) {
        if (q != nullptr) (void)cudaFree(const_cast<void*>(q));
    }
    t = {};
    p = {};
}

// Form::Packed. Copies the kept rows `ids` of the INT8 head w_int8 [V, H] of the drafter with their scales and Markov rows,
// and packs them like the whole head. All or nothing: after an error, or without memory for all of it, both are empty.
inline cudaError_t build_packed(
    Tables& t, PackedTables& p, const std::vector<int32_t>& ids, int rows, const int8_t* w_int8, const float* row_scale, int H,
    const int8_t* mk_w, const float* mk_sc, int D_mk, bool want_draft5, cudaStream_t stream
) {
    if (t.block != nullptr || p.row_ids != nullptr || rows <= 0 || ids.size() < static_cast<size_t>(rows) || !w_int8 || H <= 0 || H % 16 != 0) {
        return cudaErrorInvalidValue;
    }
    const size_t id_bytes = static_cast<size_t>(rows) * sizeof(int32_t);
    cudaError_t st = cudaMalloc(&p.row_ids, id_bytes);
    if (st == cudaSuccess) st = cudaMalloc(&p.w_int8, static_cast<size_t>(rows) * H);
    if (st == cudaErrorMemoryAllocation) (void)cudaGetLastError();
    if (st == cudaSuccess) st = cudaMemcpy(p.row_ids, ids.data(), id_bytes, cudaMemcpyHostToDevice);
    if (st == cudaSuccess) st = build(t, rows, p.row_ids, mk_w, mk_sc, row_scale, D_mk, stream);
    if (st == cudaSuccess) {
        dvoc_gather_head_kernel<<<1024, 64, 0, stream>>>(reinterpret_cast<const uint4*>(w_int8), p.row_ids, rows, H / 16,
                                                         reinterpret_cast<uint4*>(p.w_int8));
        st = cudaGetLastError();
        if (st == cudaSuccess) st = cudaStreamSynchronize(stream);
    }
    if (st == cudaSuccess) st = ds41::dspark_p17f::prepare_packed7(p, p.w_int8, t.row_scale, rows, H, want_draft5);
    if (st == cudaSuccess && !p.valid()) st = cudaErrorMemoryAllocation; // it leaves out the packed form without memory
    if (st != cudaSuccess) release(t, p);
    return st;
}

// Logits [draft_rows, t.rows] of the kept rows with the kernels of the whole head for that number of draft rows.
inline bool launch_head(const Tables& t, const PackedTables& p, const __nv_bfloat16* x, float* y, int draft_rows, int H, cudaStream_t stream) {
    namespace head = ds41::runtime::dspark_int8;
    return ds41::p37d::can_launch_packed7(draft_rows, t.rows, H, false, false)
        ? head::launch_head_5120<7>(x, nullptr, t.row_scale, y, draft_rows, t.rows, stream, p.packed7)
        : head::launch_dspark_int8_head(x, p.w_int8, t.row_scale, y, draft_rows, t.rows, H, stream);
}

} // namespace dvoc
