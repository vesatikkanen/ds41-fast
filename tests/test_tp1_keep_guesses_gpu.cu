// One GPU, simulated drive. Read the compact bytes after the two production waits,
// then check the new residents after promotion. Repeat with the larger guess ring.
#include "ds41_tp2_nvme_proxy.hpp"
#include "ds41_tp2_split_moe.cuh"

namespace {
using namespace ds41::tp2;
namespace sp = ds41::tp2_split_moe;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL %d: %s\n", __LINE__, #x); std::exit(1); } } while (0)
#define CUDA(x) CHECK((x) == cudaSuccess)

struct State {
    Tp2DoorbellAbi db;
    Tp2SplitSlotTable table;
    uint64_t seq;
    uint32_t wait, fault;
    int32_t count, ids[2];
};

__global__ void snapshot(const uint8_t* const* table, const int32_t* ids, uint8_t* out, size_t stride, size_t lo, size_t hi) {
    const unsigned i = blockIdx.y;
    const auto* ref = abi_dev_ld_acquire_sys_ptr(table + ids[i]);
    if (!ref) return;
    const volatile uint32_t* src = reinterpret_cast<const uint32_t*>(slot_ref_address(ref));
    auto* dst = reinterpret_cast<uint32_t*>(out + i * stride);
    for (size_t j = lo / 4 + blockIdx.x * blockDim.x + threadIdx.x; j < hi / 4; j += gridDim.x * blockDim.x) dst[j] = src[j];
}

std::vector<uint8_t> run(bool keep, bool whole) {
    constexpr size_t bytes = compact_slot_layout(2304).stride_bytes;
    constexpr size_t w13 = compact_slot_layout(2304).off_w2;
    constexpr size_t capacity = (kNumLayers + 4u) * bytes;
    State* h = nullptr;
    Tp2HostNumaSlab slab;
    CHECK(slab.alloc(capacity + kPageBytes, true, true) && slab.is_cuda_vmm());
    uint8_t *pool = slab.bytes_ptr(), *fixed = nullptr, *out = nullptr;
    sp::PromoOrders* orders = nullptr;
    uint32_t* ctr = nullptr;
    CUDA(cudaHostAlloc(reinterpret_cast<void**>(&h), sizeof(State), cudaHostAllocDefault));
    CUDA(cudaMalloc(&fixed, bytes));
    CUDA(cudaMalloc(&out, 2 * bytes));
    CUDA(cudaMalloc(&orders, sizeof(*orders)));
    CUDA(cudaMalloc(&ctr, sp::kTp2PromoCtrWords * sizeof(*ctr)));
    CUDA(cudaMemset(orders, 0, sizeof(*orders)));
    CUDA(cudaMemset(ctr, 0, sp::kTp2PromoCtrWords * sizeof(*ctr)));
    CUDA(cudaMemset(out, 0, 2 * bytes));
    h->db.reset();
    h->wait = 1;
    h->fault = 0;
    h->count = 2;
    h->ids[0] = 100;
    h->ids[1] = 102;

    Tp2ExpertCacheConfig cfg{};
    cfg.world_size = cfg.writable_slots = 1;
    cfg.expert_slot_bytes = bytes;
    cfg.has_explicit_layer_caps = true;
    cfg.explicit_layer_caps.fill(1);
    cfg.explicit_layer_caps[0] = 2;
    Tp2ExpertCacheDir cache;
    CHECK(cache.init(cfg));
    DriveCells cells;
    std::vector<DriveCell> initial;
    append_cells(initial, pool, kNumLayers + 4u, bytes, 0, 0);
    CHECK(cells.init(1, 2, 2, std::move(initial)));
    Tp2PoolBacking b{};
    b.mode = PoolBackingMode::HybridCudaMallocHostNuma;
    b.cells = &cells;
    b.slot_bytes = bytes;
    b.resident_layer_bases[0] = fixed;
    b.demand_staging_base = pool + kNumLayers * bytes;
    b.probation_base = b.demand_staging_base + 2 * bytes;
    b.demand_staging_slots = b.probation_slots = 2;
    b.probation_buf_idx = 0;
    b.file_data_offset = 0;
    auto disk = std::make_unique<SimUringBackend>([](uint64_t off, void* dst, uint32_t n) {
        for (size_t i = 0; i < n / 8; ++i) static_cast<uint64_t*>(dst)[i] = (off / 8 + i) * 0x9E3779B97F4A7C15ULL;
        return true;
    });
    NvmeArbiter arb;
    Tp2NvmeUringEngine engine;
    CHECK(engine.init({}, std::move(disk), {{pool, capacity}, {pool + capacity, kPageBytes}}, 1, pool + capacity, -1, -1, &arb));
    Tp2NvmeProxy proxy;
    Tp2NvmeProxyConfig pc{};
    pc.pin_cpu = -1;
    pc.lookahead_max = 1;
    pc.keep_guesses = keep;
    pc.lookahead_whole = whole;
    CHECK(proxy.init(pc, &cache, &engine, &arb, &h->db, nullptr, b, &h->table) && proxy.start());
    for (uint32_t e = 100; e <= 102; ++e) {
        proxy.publish_lookahead_hint(0, &e, 1);
        const auto ready = (e - 99) * (whole ? bytes : w13);
        for (int j = 0; j < 20000 && proxy.stats().lookahead_bytes < ready; ++j)
            std::this_thread::sleep_for(std::chrono::microseconds(100));
        CHECK(proxy.stats().lookahead_bytes == ready);
    }
    const uint16_t ids[] = {100, 102};
    CHECK(proxy.submit_layer_ring_slot(0, ids, 2, 1, DOORBELL_FLAG_ROLE_MAJOR_SPLIT | DOORBELL_FLAG_EARLY_PROMOTE, &h->seq));
    auto** cold = h->table.cold_staging_ptrs[0];
    auto** hot = h->table.hot_slot_ptrs[0];
    CUDA(sp::launch_tp2_wait_cold_w13(&h->db, &h->seq, &h->wait, &h->count, &h->fault, nullptr, 200000000u,
                                      nullptr, nullptr, nullptr, nullptr, orders));
    snapshot<<<dim3(64, 2), 256>>>(cold, h->ids, out, bytes, 0, w13);
    sp::rt_tp2_promote_w13_early_kernel<<<16, 256>>>(&h->db, &h->seq, &h->wait, orders, ctr, 0, bytes);
    CUDA(sp::launch_tp2_wait_cold(&h->db, &h->seq, &h->wait, &h->count, &h->fault, nullptr, 200000000u,
                                  nullptr, nullptr, nullptr, nullptr, orders));
    snapshot<<<dim3(64, 2), 256>>>(cold, h->ids, out, bytes, w13, bytes);
    CUDA(sp::launch_tp2_promote_staging_to_resident(&h->db, &h->seq, &h->wait, &h->fault, hot, cold, ctr, 0, nullptr,
        bytes, 16, h->table.hot_slot_ids[0], h->table.cold_staging_slots[0], h->ids, &h->count, nullptr, 0, nullptr, 0, true, orders));
    CUDA(cudaDeviceSynchronize());
    proxy.stop();
    CHECK(!h->fault && !h->db.fault && h->db.promo_done_seq == h->seq && proxy.residents_in_place());
    CHECK(cells.version() == 1 && h->db.out_probation_hits == (keep ? 2u : 1u));
    std::vector<uint8_t> got(2 * bytes), resident(bytes);
    CUDA(cudaMemcpy(got.data(), out, got.size(), cudaMemcpyDeviceToHost));
    for (int i = 0; i < 2; ++i) {
        CHECK(!cold[ids[i]] && hot[ids[i]]);
        CUDA(cudaMemcpy(resident.data(), slot_ref_address(hot[ids[i]]), bytes, cudaMemcpyDefault));
        CHECK(std::memcmp(resident.data(), got.data() + i * bytes, bytes) == 0);
        for (size_t j = 0; j < bytes / 8; ++j) {
            uint64_t word;
            std::memcpy(&word, resident.data() + j * 8, 8);
            CHECK(word == (ids[i] * (bytes / 8) + j) * 0x9E3779B97F4A7C15ULL);
        }
    }
    proxy.stop_and_detach();
    engine.shutdown();
    CUDA(cudaFree(ctr));
    CUDA(cudaFree(orders));
    CUDA(cudaFree(out));
    CUDA(cudaFree(fixed));
    CHECK(slab.free());
    CUDA(cudaFreeHost(h));
    return got;
}
} // namespace

int main() {
    CUDA(cudaSetDevice(0));
    for (bool whole : {false, true}) {
        const auto baseline = run(false, whole);
        CHECK(run(true, whole) == baseline);
    }
    std::puts("PASS kept guesses");
}
