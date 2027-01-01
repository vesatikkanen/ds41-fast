#pragma once
// GPU side of ds41_dense_one_copy.hpp: packed FP8 weights back to the raw bytes, and the comparison at the start.

#include "ds41_dense_one_copy.hpp"
#include "ds41_host_pretouch.hpp"
#include "ds41_page_kinds.hpp"
#include "ds41_z2b_mxfp8.hpp"
#include "ds41_z2b_mxfp8_cuda.cuh"
#include "ds41_z2b_runtime_bridge.cuh"

#include <cuda.h>
#include <cuda_runtime.h>

#include <array>
#include <vector>

namespace ds41::dense_one {

// The decoder of the check at the start (z2b_verify_roundtrip_gpu_kernel) with a store in place of the comparison. One
// block writes 8 rows, warp g one of the four groups of panels. `stride`: bytes from one row of `out` to the next.
__global__ __launch_bounds__(128) void unpack_kernel(z2b::Z2bView W, uint8_t* __restrict__ out, uint32_t stride) {
    using namespace z2b;
    __shared__ uint32_t sm_ring[kGroupsPerRowTile][kRingWords];
    const uint32_t warp = threadIdx.x >> 5u, lane = threadIdx.x & 31u, r = lane >> 2u, t = lane & 3u;
    const uint32_t tile = blockIdx.x, P = W.K >> 6u, grp = tile * kGroupsPerRowTile + warp;
    const uint64_t pol  = ptx::evict_first_pol();
    uint32_t p0 = 0u, p1 = 0u;
    group_panels(P, warp, p0, p1);
    if (p0 >= p1) return;
    const uint32_t* const panels = W.panels + static_cast<size_t>(tile) * P * kPanelWords;
    dev::RingEscReader es;
    es.begin(sm_ring[warp], W.esc, __ldg(W.boff + grp), __ldg(W.boff + grp + 1u), lane, pol);
    uint32_t cur = 0u;
    uint8_t* const row = out + static_cast<size_t>(tile * 8u + r) * stride + 4u * t;
    const auto put = [&](uint32_t panel, const Words4& w) {
        uint32_t* const p = reinterpret_cast<uint32_t*>(row + panel * 64u);
        p[0] = w.x; p[4] = w.y; p[8] = w.z; p[12] = w.w;
    };
    for (uint32_t p = p0; p < p1; p += 2u) {
        dev::PanelPairRegs pr;
        pr.template load<true>(panels, p, p1, P, lane, pol);
        const bool two = p + 1u < p1;
        Words4 w0, w1;
        pr.decode(es, cur, two, W.t0, lane, pol, w0, w1);
        put(p, w0);
        if (two) put(p + 1u, w1);
    }
}

inline cudaError_t launch_unpack(const z2b::Z2bView& w, uint8_t* out, uint32_t stride, cudaStream_t stream) {
    if (!w.panels || !w.esc || !w.boff || !out || stride < w.K || (stride & 63u) != 0u ||
        (reinterpret_cast<uintptr_t>(out) & 63u) != 0u || !z2b::shape_ok(w.N, w.K, w.scale_mode) ||
        w.panel_layout != static_cast<uint32_t>(z2b::PanelLayout::WeftPairInterleaved)) {
        return cudaErrorInvalidValue;
    }
    unpack_kernel<<<w.N >> 3u, 128, 0, stream>>>(w, out, stride);
    return cudaPeekAtLastError();
}

// Adds the number of 16-byte words that differ. `b` has no gaps, `a` has `stride` words from one row to the next.
__global__ void count_differences_kernel(const uint4* a, uint32_t stride, const uint4* b, uint32_t row_words, uint32_t rows, uint32_t* count) {
    const uint64_t words = static_cast<uint64_t>(rows) * row_words;
    uint32_t n = 0u;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < words;
         i += static_cast<uint64_t>(gridDim.x) * blockDim.x) {
        const uint4 x = a[i / row_words * stride + i % row_words], y = b[i];
        n += ((x.x ^ y.x) | (x.y ^ y.y) | (x.z ^ y.z) | (x.w ^ y.w)) != 0u;
    }
    if (n != 0u) atomicAdd(count, n);
}

// A matrix that no packed kernel reads moves from host memory to the GPU and keeps its address there. `owned` has room.
inline cudaError_t place_raw(HostStore& store, int layer, int kind, std::vector<void*>& owned) {
    const HostStore::Matrix* m = store.find(layer, kind);
    void*                    p = nullptr;
    cudaError_t              st = cudaMalloc(&p, m->bytes());
    if (st != cudaSuccess) return st;
    owned.push_back(p);
    ds41::pretouch_host_pages(m->raw, static_cast<size_t>(m->bytes()));
    st = cudaMemcpy(p, m->raw, m->bytes(), cudaMemcpyHostToDevice);
    if (st == cudaSuccess) store.stays_raw(layer, kind, static_cast<const uint8_t*>(p));
    return st;
}

// One matrix. One node packs it as one block. Two nodes pack the halves of an encoder layer on their own, so that decode
// reads the blob of its half. Prefill needs both.
struct Packed {
    struct Block { z2b::Z2bView view{}; uint64_t at = 0u; }; // `at`: its first byte in the raw matrix
    std::array<Block, 2> block{};
    int                  n = 0;          // 0: raw on the GPU
    uint32_t             row_bytes = 0u; // of the raw matrix
    uint64_t bytes() const noexcept {
        uint64_t sum = 0u;
        for (int i = 0; i < n; ++i) sum += static_cast<uint64_t>(block[static_cast<size_t>(i)].view.N) * block[static_cast<size_t>(i)].view.K;
        return sum;
    }
};

// One address range for the packed matrices, one behind the other. cudaMalloc rounds each of them up to pages of 2 MiB. Here
// a page is taken when the first matrix reaches it.
class BlobRange {
public:
    BlobRange() = default;
    ~BlobRange() { close(); }
    BlobRange(const BlobRange&)            = delete;
    BlobRange& operator=(const BlobRange&) = delete;

    // Takes addresses for `blobs` pieces of `most` bytes together, and no memory. False: use cudaMalloc.
    bool open(size_t most, size_t blobs) {
        CUdevice dev = 0;
        (void)cudaFree(nullptr); // makes the CUDA context of this thread
        if (base_ != 0u || cuCtxGetDevice(&dev) != CUDA_SUCCESS) return false;
        prop_.type          = CU_MEM_ALLOCATION_TYPE_PINNED;
        prop_.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        prop_.location.id   = dev;
        access_.location    = prop_.location;
        access_.flags       = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
        if (cuMemGetAllocationGranularity(&page_, &prop_, CU_MEM_ALLOC_GRANULARITY_RECOMMENDED) != CUDA_SUCCESS || page_ == 0u) return false;
        size_ = (most + blobs * kAlign + page_ - 1u) / page_ * page_;
        pages_.reserve(size_ / page_);
        if (cuMemAddressReserve(&base_, size_, page_, 0u, 0u) == CUDA_SUCCESS) return true;
        base_ = 0u;
        return false;
    }
    // The place for the next piece, which belongs to `layer`. A second call without keep() gives the same place again.
    void* next(int layer, size_t bytes) noexcept {
        end_ = used_;
        give_back_rest(); // no page stays behind a smaller piece, and only a piece that gets its place can be kept
        const size_t end = used_ + bytes;
        if (base_ == 0u || bytes == 0u || end > size_ || lost_) return nullptr;
        while (end > mapped_) {
            size_t more = (end - mapped_ + page_ - 1u) / page_ * page_;
            CUmemGenericAllocationHandle h = 0u;
            if (pages_.size() == pages_.capacity() || !take_pages(layer, more, h)) return nullptr;
            pages_.push_back({h, more, from_stock_, layer});
            const bool on = cuMemMap(base_ + mapped_, more, 0u, h, 0u) == CUDA_SUCCESS;
            if (!on || cuMemSetAccess(base_ + mapped_, more, &access_, 1u) != CUDA_SUCCESS) {
                if ((!on || cuMemUnmap(base_ + mapped_, more) == CUDA_SUCCESS) && cuMemRelease(h) == CUDA_SUCCESS) pages_.pop_back();
                else lost_ = true; // still in pages_
                return nullptr;
            }
            mapped_ += more;
        }
        end_ = end;
        return reinterpret_cast<void*>(base_ + used_);
    }
    void   keep() noexcept { used_ = (end_ + kAlign - 1u) / kAlign * kAlign; }
    // The piece at `p` is not needed, and neither is any behind it.
    void   back_to(const void* p) noexcept {
        const CUdeviceptr at = reinterpret_cast<CUdeviceptr>(p);
        if (at >= base_ && at < base_ + used_) used_ = end_ = at - base_;
    }
    // Gives back the pages behind the last piece that was kept.
    void   give_back_rest() noexcept {
        if (base_ == 0u || lost_ || pages_.empty() || mapped_ - pages_.back().bytes < used_) return;
        lost_ = cudaDeviceSynchronize() != cudaSuccess; // cudaFree waits for the kernels, cuMemUnmap does not
        while (!lost_ && !pages_.empty() && mapped_ - pages_.back().bytes >= used_) {
            const Pages p = pages_.back();
            lost_ = cuMemUnmap(base_ + mapped_ - p.bytes, p.bytes) != CUDA_SUCCESS || cuMemRelease(p.handle) != CUDA_SUCCESS;
            if (lost_) break;
            pages_.pop_back();
            mapped_ -= p.bytes;
        }
    }
    // Where the pages of each four layers are, for log_speed(). DS41_PAGE_KINDS changes the kind of the pages between two layers.
    std::vector<page_kinds::Span> four_layers() const {
        std::vector<page_kinds::Span> out;
        size_t                        at = base_;
        for (const Pages& p : pages_) {
            if (out.empty() || out.back().layer != p.layer / 4) out.push_back({at, 0u, p.layer / 4});
            out.back().bytes += p.bytes;
            at += p.bytes;
        }
        return out;
    }
    size_t bytes() const noexcept { return mapped_; } // memory, whole pages
    size_t used() const noexcept { return used_; }
    size_t sorted() const noexcept { // DS41_PAGE_KINDS: of used() in pages of the kind of the layer
        size_t at = 0u, n = 0u;
        for (const Pages& p : pages_) {
            if (p.from_stock && at < used_) n += std::min(p.bytes, used_ - at);
            at += p.bytes;
        }
        return n;
    }
    bool   lost() const noexcept { return lost_; } // memory could not be given back: do not start

private:
    static constexpr size_t kAlign = 4096u;
    struct Pages { CUmemGenericAllocationHandle handle; size_t bytes; bool from_stock; int layer; };

    // Whole pages for `bytes` bytes that a blob of `layer` is the first to reach. With DS41_PAGE_KINDS it is one page of the
    // kind of this layer, and `bytes` tells so. The handle goes back with cuMemRelease().
    bool take_pages(int layer, size_t& bytes, CUmemGenericAllocationHandle& h) noexcept {
        from_stock_ = page_ == page_kinds::kPageBytes && page_kinds::take(layer, h);
        if (from_stock_) {
            bytes = page_;
            return true;
        }
        return cuMemCreate(&h, bytes, &prop_, 0u) == CUDA_SUCCESS;
    }
    void close() noexcept {
        if (base_ == 0u) return;
        // cudaFree waits for the kernels, cuMemUnmap does not. If the GPU no longer answers, the memory stays until the process ends.
        bool   back = !lost_ && cudaDeviceSynchronize() == cudaSuccess;
        size_t at   = 0u;
        for (size_t i = 0; back && i < pages_.size(); ++i) { // what cannot be given back is left alone, Linux takes it at the end of the process
            back = cuMemUnmap(base_ + at, pages_[i].bytes) == CUDA_SUCCESS && cuMemRelease(pages_[i].handle) == CUDA_SUCCESS;
            at += pages_[i].bytes;
        }
        if (!back || cuMemAddressFree(base_, size_) != CUDA_SUCCESS) page_kinds::not_given_back();
        base_ = 0u;
    }
    CUmemAllocationProp prop_{};
    CUmemAccessDesc     access_{};
    CUdeviceptr         base_ = 0u;
    size_t              page_ = 0u, size_ = 0u, mapped_ = 0u, used_ = 0u, end_ = 0u;
    std::vector<Pages>  pages_;
    bool                from_stock_ = false; // the last page came from there
    bool                lost_ = false;
};

// The packed matrices and the buffer in which kernels find the raw bytes of one layer.
class Unpacker {
public:
    std::array<std::array<Packed, kKinds>, kNumLayers> packed{};
    BlobRange                                          blobs; // the memory of the packed matrices

    Unpacker() = default;
    Unpacker(const Unpacker&)            = delete;
    Unpacker& operator=(const Unpacker&) = delete;
    ~Unpacker() {
        for (Part& p : parts_) {
            if (p.unpacked) (void)cudaEventDestroy(p.unpacked);
            if (p.read) (void)cudaEventDestroy(p.read);
        }
        close();
    }
    cudaError_t init(const Layout& layout) {
        layout_ = layout;
        cudaError_t st = cudaMalloc(&buffer_, layout.bytes);
        for (Part& p : parts_) {
            if (st == cudaSuccess) st = cudaEventCreateWithFlags(&p.unpacked, cudaEventDisableTiming);
            if (st == cudaSuccess) st = cudaEventCreateWithFlags(&p.read, cudaEventDisableTiming);
        }
        return st;
    }
    // Nothing is packed, so nothing will be unpacked.
    void close() noexcept {
        if (buffer_) (void)cudaFree(buffer_);
        buffer_ = nullptr;
        layout_ = {};
    }
    uint8_t*      place(int kind) const noexcept { return buffer_ + layout_.at[static_cast<size_t>(kind)]; }
    uint64_t      bytes() const noexcept { return layout_.bytes; }
    const Packed& matrix(int layer, int kind) const noexcept { return packed[static_cast<size_t>(layer)][static_cast<size_t>(kind)]; }

    // Unpacks one part of `layer` on `stream`, unless it is there. The caller launches its kernels on the same stream and
    // then calls launched(). Or it launches nothing, and a later need() finds the layer unpacked.
    cudaError_t need(int layer, int group, cudaStream_t stream) {
        Part&                   p   = parts_[static_cast<size_t>(group)];
        cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
        cudaError_t             st  = cudaStreamIsCapturing(stream, &cap);
        if (st != cudaSuccess) return st;
        const bool recording = cap != cudaStreamCaptureStatusNone;
        const auto s = p.owner.begin(layer, stream, recording);
        if (s.wait_readers) st = cudaStreamWaitEvent(stream, p.read, 0);
        if (st == cudaSuccess && s.wait_unpack) st = cudaStreamWaitEvent(stream, p.unpacked, 0);
        if (s.unpack) {
            for (int k = 0; k < kKinds; ++k) {
                if (group_of(k) != group) continue;
                const Packed& w = matrix(layer, k);
                for (int i = 0; i < w.n && st == cudaSuccess; ++i) {
                    const auto& b = w.block[static_cast<size_t>(i)];
                    st = launch_unpack(b.view, place(k) + b.at, w.row_bytes, stream);
                }
            }
            if (st == cudaSuccess && !recording) st = cudaEventRecord(p.unpacked, stream);
        }
        if (st != cudaSuccess) p.owner.forget(stream);
        return st;
    }
    // The kernels that read the part are on `stream`, or one of them has failed.
    void launched(int group, cudaStream_t stream) noexcept {
        Part&                   p   = parts_[static_cast<size_t>(group)];
        cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
        const bool recording = cudaStreamIsCapturing(stream, &cap) != cudaSuccess || cap != cudaStreamCaptureStatusNone;
        if (!recording && cudaEventRecord(p.read, stream) != cudaSuccess) (void)cudaStreamSynchronize(stream);
        p.owner.end(stream, recording);
    }
    // A graph has been started or recorded on `stream`. If it unpacks, the buffer holds another layer than the owner remembers.
    void graph_ran(cudaStream_t stream) noexcept {
        for (Part& p : parts_) {
            if (!p.owner.recorded()) continue;
            if (cudaEventRecord(p.read, stream) != cudaSuccess) (void)cudaStreamSynchronize(stream);
            p.owner.forget(stream);
        }
    }

private:
    struct Part {
        BufferOwner owner;
        cudaEvent_t unpacked = nullptr;
        cudaEvent_t read     = nullptr;
    };
    Layout                    layout_{};
    uint8_t*                  buffer_ = nullptr;
    std::array<Part, kGroups> parts_{};
};

// The kinds in the order of Kind.
inline constexpr z2b::Z2bMatrixKind kMatrixKind[kKinds] = {z2b::Z2bMatrixKind::WqB, z2b::Z2bMatrixKind::WoA, z2b::Z2bMatrixKind::WoB,
                                                           z2b::Z2bMatrixKind::SharedW2};

// Hands the raw weights in host memory to the encoder. What comes back is unpacked in the buffer and compared byte by byte.
// Then the raw matrix is freed, with two blocks after the second one.
class Packer : public z2b::HostWeights {
public:
    uint64_t raw_bytes = 0u; // of the matrices that are packed
    uint32_t matrices  = 0u;

    Packer(HostStore& store, Unpacker& gpu) : store_(store), gpu_(gpu) {}
    virtual ~Packer() { if (count_) (void)cudaFree(count_); }
    Packer(const Packer&)            = delete;
    Packer& operator=(const Packer&) = delete;
    cudaError_t init() {
        uint64_t bytes = 0u;
        for (int L = 0; L < kNumLayers; ++L) {
            for (int k = 0; k < kKinds; ++k) if (const auto* m = store_.find(L, k)) bytes += m->bytes();
        }
        (void)gpu_.blobs.open(bytes, 2u * kNumLayers * kKinds);
        return cudaMalloc(&count_, sizeof(uint32_t));
    }
    // May the start go on? `some` is the bridge's answer. Without an error nothing was worth packing, or there is too little
    // memory for it. Then all matrices stay raw.
    bool right(bool some, bool error) const noexcept { return some ? matrices != 0u : !error && matrices == 0u; }
    void* room(int layer, size_t bytes) noexcept override { return gpu_.blobs.next(layer, bytes); }
    void  dropped(int layer, z2b::Z2bMatrixKind kind, const void* blob) noexcept override {
        gpu_.packed[static_cast<size_t>(layer)][static_cast<size_t>(kind_of(kind))] = {};
        gpu_.blobs.back_to(blob);
    }

    Raw raw(int layer, z2b::Z2bMatrixKind kind) const noexcept override {
        const auto* m = store_.find(layer, kind_of(kind));
        return m ? Raw{m->raw, static_cast<uint32_t>(m->block.rows), static_cast<uint32_t>(m->block.cols)} : Raw{};
    }
    bool packed(int layer, z2b::Z2bMatrixKind kind, uint64_t at, const z2b::Z2bView& view, const uint8_t* d_raw, cudaStream_t stream) noexcept override {
        const int   k = kind_of(kind);
        const auto* m = store_.find(layer, k);
        if (!m) return false;
        Packed&        p   = gpu_.packed[static_cast<size_t>(layer)][static_cast<size_t>(k)];
        const uint32_t row = static_cast<uint32_t>(m->block.cols);
        uint8_t* const out = gpu_.place(k) + at;
        uint32_t       bad = 1u;
        if (p.n == 2 || at + static_cast<uint64_t>(view.N - 1u) * row + view.K > m->bytes() ||
            launch_unpack(view, out, row, stream) != cudaSuccess || cudaMemsetAsync(count_, 0, sizeof(uint32_t), stream) != cudaSuccess) return false;
        count_differences_kernel<<<1024, 256, 0, stream>>>(reinterpret_cast<const uint4*>(out), row / 16u,
            reinterpret_cast<const uint4*>(d_raw), view.K / 16u, view.N, count_);
        if (cudaGetLastError() != cudaSuccess || cudaMemcpyAsync(&bad, count_, sizeof(bad), cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
            cudaStreamSynchronize(stream) != cudaSuccess || bad != 0u) return false;
        gpu_.blobs.keep();
        p.block[static_cast<size_t>(p.n++)] = {view, at};
        p.row_bytes = row;
        if (p.bytes() < m->bytes()) return true; // the other half comes next
        store_.free_raw(layer, k);
        raw_bytes += p.bytes();
        ++matrices;
        return true;
    }

private:
    static int kind_of(z2b::Z2bMatrixKind kind) noexcept {
        for (int k = 0; k < kKinds; ++k) if (kMatrixKind[k] == kind) return k;
        return -1;
    }
    HostStore& store_;
    Unpacker&  gpu_;
    uint32_t*  count_ = nullptr; // differing words, on the GPU
};

// After the packing: what did not pack goes to the GPU raw. `owned` and `ids` have room for all matrices.
inline cudaError_t place_rest(HostStore& store, Unpacker& gpu, std::vector<void*>& owned, std::vector<Id>& ids, uint64_t& bytes) {
    for (int L = 0; L < kNumLayers; ++L) {
        for (int k = 0; k < kKinds; ++k) {
            const auto* m = store.find(L, k);
            if (!m || !m->raw) continue;
            const uint64_t n = m->bytes();
            if (const cudaError_t st = place_raw(store, L, k, owned); st != cudaSuccess) return st;
            ids.push_back({L, k});
            bytes += n;
        }
    }
    return cudaSuccess;
}

} // namespace ds41::dense_one
