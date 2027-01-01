// One GPU, no weights. Compare the pool before verify and after rollback or cancellation.
#include "ds41_tp4_runtime.hpp"
#include <cstdio>

namespace {
using namespace ds41;
#define REQUIRE(x) do { if (!(x)) { std::fprintf(stderr, "line %d: %s\n", __LINE__, #x); std::exit(1); } } while (0)

__global__ void pattern(uint32_t* p, int n, uint32_t seed) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) p[i] = seed ^ (i * 2654435761u);
}

enum Case { Reject, Lose, Win, Cancel, Tight };

std::vector<uint8_t> run(cudaStream_t s, bool fast, int base, int32_t k, Case mode, bool corrupt = false) {
    runtime::Ds41KvPool p;
    const int tokens = mode == Tight ? 64 : 512;
    constexpr int layers = 3;
    REQUIRE(p.init(2, tokens, layers, 262144, s));
    REQUIRE(cudaDeviceSynchronize() == cudaSuccess);
    const auto l = kv_layout::kv_pool_layout(2, tokens, layers, 262144, p.packed_only());
    REQUIRE(p.mapped_pages() == l.pages);
    const int32_t slot = 1, fork = 0, depth = 2, len = mode == Lose ? 1 : 3;
    auto reserve = [&](int end) {
        int lengths[kNumKvSources];
        for (int i = 0; i < kNumKvSources; ++i) lengths[i] = end / kKvCompressRatios[i];
        REQUIRE(p.ensure_compressed_capacity_all_sources(slot, lengths, s, true));
        p.set_slot_seq_len(slot, end);
    };
    reserve(base);
    const int before = p.used_pages();
    std::vector<uint8_t> bytes;
    auto save = [&](const void* ptr, size_t n) {
        if (!n) return;
        const size_t off = bytes.size();
        bytes.resize(off + n);
        REQUIRE(cudaMemcpy(bytes.data() + off, ptr, n, cudaMemcpyDeviceToHost) == cudaSuccess);
    };
    auto state = [&](bool init) {
        uint32_t seed = 0x7fc12345u;
        auto buffer = [&](void* ptr, size_t n) {
            if (!n) return;
            if (init) pattern<<<(n / 4 + 255) / 256, 256, 0, s>>>(static_cast<uint32_t*>(ptr), n / 4, seed++);
            else save(ptr, n);
        };
        if (!init) {
            REQUIRE(cudaStreamSynchronize(s) == cudaSuccess);
            save(p.d_page_tables(), l.tables);
            save(p.d_slot_swa_src(), l.slot_int);
            save(p.d_slot_snap_base(), l.slot_int);
        }
        buffer(p.d_win_ring(), l.win);
        buffer(p.d_carry_ckv(), l.carry);
        buffer(p.d_carry_cscore(), l.carry);
        buffer(p.d_carry_pos(), l.carry_pos);
        buffer(p.d_spec_even_pos(), l.spec_even_pos);
        buffer(p.d_comp_kv_pool(), l.comp);
        buffer(p.d_idx_k_pool(), l.idx);
        buffer(p.d_comp_kv_fp4_pool(), l.comp_fp4);
        buffer(p.d_idx_k_packed_pool(), l.idx_packed);
    };
    state(true);
    int32_t pos[3] = {base - 1, base - 1, base - 1};
    REQUIRE(cudaMemcpyAsync(p.d_carry_pos() + slot * 3, pos, sizeof(pos), cudaMemcpyHostToDevice, s) == cudaSuccess);
    if (mode != Reject) {
        const bool ok = p.prepare_fork_slots(slot, 1, &fork, base, &depth, s, &len, fast);
        REQUIRE(ok == (mode != Tight));
        if (!ok) REQUIRE(!p.has_active_fork() && p.used_pages() == before && !p.gpu_sync_lost());
    }
    REQUIRE(fast ? p.snapshot_slots_for_spec_batch(&slot, &k, 1, s) : p.snapshot_slot_for_spec(slot, k, s));
    REQUIRE(p.spec_armed(slot, base) && p.batched_snapshot_calls() == unsigned(fast));
    if (mode == Cancel) {
        REQUIRE(p.reset_slot(slot, s));
        REQUIRE(p.used_pages() == 0);
    } else {
        state(false);
        reserve(base + k + 1);
        // Overwrite the ring and invalidate all three carries to force the restore reads.
        for (auto buf : {p.d_carry_ckv(), p.d_carry_cscore()})
            REQUIRE(cudaMemsetAsync(buf + slot * 3 * kHeadDim, 0, l.carry / 2, s) == cudaSuccess);
        REQUIRE(cudaMemsetAsync(p.d_carry_pos() + slot * 3, 0xff, sizeof(pos), s) == cudaSuccess);
        REQUIRE(cudaMemsetAsync(p.d_win_ring() + slot * layers * kSwaWindow * kHeadDim,
                                0x5a, l.win / 2, s) == cudaSuccess);
        if (mode == Win && (base + depth + 3) % 2) {
            for (int i = 0; i < 3; ++i) {
                pos[i] = base + depth + 2;
                REQUIRE(cudaMemcpyAsync(p.d_spec_even_pos() + i * kv_layout::kMaxSpecEvenSlots,
                                        pos + i, sizeof(int32_t), cudaMemcpyHostToDevice, s) == cudaSuccess);
            }
        }
        if (p.has_active_fork()) REQUIRE(p.finish_fork_slots(slot, mode == Win ? 0 : -1, s, 2));
        if (mode != Win) {
            REQUIRE(p.truncate_slot(slot, base, s));
            REQUIRE(p.used_pages() == before);
        }
        REQUIRE(p.slot_seq_len(slot) == (mode == Win ? base + depth + 3 : base));
    }
    REQUIRE(!p.has_active_fork() && !p.has_any_spec_snapshot() && !p.gpu_sync_lost());
    if (corrupt) {
        const size_t last = (slot * layers * kSwaWindow + ((base + k) & 127)) * kHeadDim;
        REQUIRE(cudaMemsetAsync(p.d_win_ring() + last, 0, 16, s) == cudaSuccess);
    }
    state(false);
    return bytes;
}
} // namespace

int main() {
    cudaStream_t s;
    REQUIRE(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking) == cudaSuccess);
    for (const char* packed : {"1", "0"}) {
        REQUIRE(setenv("DS41_KV_PACKED_ONLY", packed, 1) == 0);
        for (Case mode : {Reject, Lose, Win, Cancel, Tight}) {
            for (int base : {127, 128, 253}) {
                if (mode == Tight && base != 127) continue;
                const int k = mode == Reject ? 15 : 8;
                const auto ref = run(s, false, base, k, mode);
                REQUIRE(ref == run(s, true, base, k, mode));
                if (mode == Reject && base == 127) REQUIRE(ref != run(s, true, base, k, mode, true));
            }
        }
    }
    REQUIRE(cudaStreamDestroy(s) == cudaSuccess);
    std::puts("PASS: solo KV prep\nPASS");
}
