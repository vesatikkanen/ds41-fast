// Look for allocations on the first cold layer as well as later ones.
#include "ds41_tp2_nvme_proxy.hpp"

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <new>
#include <random>

static std::atomic<bool> watching{false};
static std::atomic<unsigned> allocations{0};

[[gnu::noinline]] static void* allocate(size_t bytes, size_t alignment = 0) {
    if (watching.load(std::memory_order_relaxed)) allocations.fetch_add(1, std::memory_order_relaxed);
    void* p = nullptr;
    if (!alignment) p = std::malloc(bytes ? bytes : 1);
    else if (posix_memalign(&p, alignment, bytes ? bytes : 1) != 0) throw std::bad_alloc();
    if (!p) throw std::bad_alloc();
    return p;
}

[[gnu::noinline]] static void release(void* p) { std::free(p); }
void* operator new(size_t n) { return allocate(n); }
void* operator new[](size_t n) { return allocate(n); }
void* operator new(size_t n, std::align_val_t a) { return allocate(n, size_t(a)); }
void* operator new[](size_t n, std::align_val_t a) { return allocate(n, size_t(a)); }
void operator delete(void* p) noexcept { release(p); }
void operator delete[](void* p) noexcept { release(p); }
void operator delete(void* p, size_t) noexcept { release(p); }
void operator delete[](void* p, size_t) noexcept { release(p); }
void operator delete(void* p, std::align_val_t) noexcept { release(p); }
void operator delete[](void* p, std::align_val_t) noexcept { release(p); }
void operator delete(void* p, size_t, std::align_val_t) noexcept { release(p); }
void operator delete[](void* p, size_t, std::align_val_t) noexcept { release(p); }

namespace {
using namespace ds41::tp2;

void check(bool ok, const char* test, int line) {
    if (!ok) {
        std::fprintf(stderr, "line %d, %s (allocations %u)\n", line, test, allocations.load());
        std::abort();
    }
}
#define CHECK(x) check(!!(x), #x, __LINE__)

// Independent reference. A cut must preserve the order, tags, buffer and byte ranges.
void test_tail() {
    std::mt19937 rng(93047);
    std::vector<uint8_t> block(32 * kMdtsBytes);
    for (unsigned trial = 0; trial < 4000; ++trial) {
        const uint32_t count = rng() % 17;
        const uint32_t cuts = rng() % (2 * kReadTailCommands);
        std::vector<UringReadSqe> reads;
        reads.reserve(count + cuts);
        uint32_t chunks = 0;
        for (unsigned i = 0; i < count; ++i) {
            UringReadSqe s{};
            s.len = (1 + rng() % (block.size() / kPageBytes)) * kPageBytes;
            s.dst = block.data();
            s.buf_index = i;
            s.file_offset = uint64_t{i} << 32;
            s.user_data = encode_user_data(i + 11, s.len);
            chunks += 1 + (s.len - 1) / kMdtsBytes;
            reads.push_back(s);
        }
        const auto original = reads;
        watching = true;
        split_read_tail(reads, cuts);
        watching = false;
        CHECK(!allocations.load());
        uint32_t before = chunks > cuts ? chunks - cuts : 0;
        size_t j = 0;
        for (const auto& s : original) {
            for (uint32_t pos = 0; pos < s.len;) {
                const uint32_t len = std::min(s.len - pos, std::max(1u, before) * kMdtsBytes);
                CHECK(j < reads.size());
                const auto& got = reads[j++];
                CHECK(got.file_offset == s.file_offset + pos && got.len == len);
                CHECK(got.dst == block.data() + pos && got.buf_index == s.buf_index && !got.is_pad);
                CHECK(got.user_data == encode_user_data(s.buf_index + 11, len));
                pos += len;
                if (before) before -= 1 + (len - 1) / kMdtsBytes;
            }
        }
        CHECK(j == reads.size());
    }
}

void test_proxy(unsigned world, StripePolicy policy, bool pipeline, bool fail, bool rotate = false) {
    constexpr uint32_t slots = 4;
    const uint64_t bytes = rotate ? compact_slot_layout(2304).stride_bytes : (18u << 20) / world;
    Tp2ExpertCacheConfig c{};
    c.world_size = world;
    c.writable_slots = rotate ? 1u : 0u;
    c.expert_slot_bytes = bytes;
    c.avg_cap = 8;
    c.nonuniform_caps = false;
    c.pin_ratio_pct = 0;
    c.explicit_pin = 0;
    Tp2ExpertCacheDir dir;
    CHECK(dir.init(c));
    Tp2HostNumaSlab staging, resident, pad, ahead, homes;
    CHECK(staging.alloc(slots * bytes, true) && resident.alloc(c.avg_cap * bytes, true));
    CHECK(pad.alloc(kPageBytes, true) && ahead.alloc(bytes, true));
    NvmeArbiter arb;
    Tp2NvmeUringEngine engine;
    Tp2NvmeEngineConfig config{};
    config.stripe_policy = policy;
    config.align_bytes = kMdtsBytes;
    config.read_window = true;
    unsigned submitted = 0;
    auto backend = std::make_unique<SimUringBackend>([&](uint64_t, void*, uint32_t) {
        ++submitted;
        if (fail) throw std::bad_alloc();
        return true;
    });
    std::vector<RegisteredBufDesc> buffers = {{staging.data(), staging.alloc_bytes()},
          {pad.data(), pad.alloc_bytes()}, {ahead.data(), ahead.alloc_bytes()}};
    if (rotate) {
        CHECK(homes.alloc(kNumLayers * bytes, false));
        buffers.push_back({homes.data(), homes.alloc_bytes()});
    }
    CHECK(engine.init(config, std::move(backend), buffers, 1, pad.data(), -1, -1, &arb));
    Tp2DoorbellAbi door{};
    door.reset();
    auto table = std::make_unique<Tp2SplitSlotTable>();
    table->clear();
    Tp2PoolBacking b{};
    b.mode = PoolBackingMode::HybridCudaMallocHostNuma;
    b.slot_bytes = bytes;
    b.file_data_offset = kPageBytes;
    b.resident_layer_bases.fill(resident.bytes_ptr()); // reads only on layer 0
    b.demand_staging_base = staging.bytes_ptr();
    b.demand_staging_slots = slots;
    b.demand_staging_buf_idx = 0;
    b.probation_base = ahead.bytes_ptr();
    b.probation_buf_idx = 2;
    b.probation_slots = 1;
    b.resident_is_device_mem = false;
    DriveCells cells;
    if (rotate) {
        std::vector<DriveCell> memory;
        append_cells(memory, homes.bytes_ptr(), kNumLayers, bytes, 3, 0);
        append_cells(memory, staging.bytes_ptr(), slots, bytes, 0, 0);
        append_cells(memory, ahead.bytes_ptr(), 1, bytes, 2, 0);
        CHECK(cells.init(1, slots, 1, std::move(memory)));
        b.cells = &cells;
    }
    Tp2NvmeProxyConfig cfg{};
    cfg.pin_cpu = -1;
    cfg.enable_role_major_pipeline = pipeline;
    cfg.lookahead_tail = true;
    cfg.lookahead_max = 1;
    uint32_t ring_fault = 0;
    Tp2NvmeProxy proxy;
    CHECK(proxy.init(cfg, &dir, &engine, &arb, &door, nullptr, b, table.get(), &ring_fault));
    CHECK(proxy.start());
    const uint16_t ids[slots] = {23, 11, 45, 37};
    watching = true;
    for (uint32_t n = 1; n <= 2 * slots; ++n) {
        const uint32_t flags = n < slots ? DOORBELL_FLAG_NO_ADMIT : DOORBELL_FLAG_NONE;
        const bool ok = proxy.submit_and_wait_layer_pipelined(0, ids, 1 + (n - 1) % slots, n, flags, {}, true, 2000);
        CHECK(ok != fail);
        CHECK(door.load_w13_done_seq_acquire() == n && door.load_done_seq_acquire() == n);
        if (!ok) break;
    }
    if (rotate && !fail) CHECK(proxy.residents_in_place() && cells.version() > 0);
    watching = false;
    proxy.stop();
    CHECK(submitted);
    CHECK((ring_fault != 0) == fail && engine.is_faulted() == fail && proxy.is_faulted() == fail);
    if (fail) {
        CHECK(door.load_fault_acquire() == kTp2FaultAborted);
        CHECK(!proxy.start());
    }
    CHECK(allocations.load() == 0);
}
} // namespace

int main() {
    test_tail();
    for (unsigned w : {1u, 2u}) {
        for (auto policy : {StripePolicy::LargeRole, StripePolicy::Adaptive, StripePolicy::Mdts128K}) {
            test_proxy(w, policy, true, false);
        }
        test_proxy(w, StripePolicy::LargeRole, false, false);
        test_proxy(w, StripePolicy::LargeRole, true, true);
    }
    test_proxy(1, StripePolicy::LargeRole, true, false, true);
    test_proxy(1, StripePolicy::LargeRole, true, true, true);
    std::puts("Drive memory: 4000 split tails, 12 proxy cases including rotation, no new on demand. PASS");
}
