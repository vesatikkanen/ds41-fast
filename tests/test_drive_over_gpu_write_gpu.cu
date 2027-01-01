// tests/test_drive_over_gpu_write_gpu.cu: may the drive write over a block that the GPU wrote just before? One Spark with the
// one-rank experts file, which is only read. No model, no server.
//
// The engine never does this: with DS41_TP1_ROTATE_SLOTS, too, only the drive writes into a cell, the GPU reads it and copies out of
// it. This looks at the memory alone, in the harder case: the GPU copies one expert into a cell, later the drive puts another one into
// the same cell. Then no old byte may come back, neither from the L2 of the GPU, which may hold the lines of the copy (also
// written, but not yet in memory), nor from a cache of the CPU. It says nothing about the order of events in the engine.
//
// The same parts as in the engine: cells in a Tp2HostNumaSlab that is registered with io_uring, the reads of
// Tp2NvmeUringEngine with the settings of the decode ring, blocks of one expert (18,100,224 bytes, W13 first), the words
// w13_seq and done_seq behind `dmb osh`, the copy kernel of the engine.
//
// One round, for one to six experts:
//   1. The GPU writes each cell: a kernel with plain stores, the copy kernel of the engine, or cudaMemcpyAsync. In half of
//      the rounds a kernel then reads the cells, as an expert kernel would.
//   2. The GPU says that it is done: by a word in host memory behind a system fence, or the CPU waits for the stream.
//   3. The CPU leaves the cells alone, reads them, or writes over them, so that its caches hold them.
//   4. A kernel on the GPU waits for w13_seq: in half of the rounds one with plain loads, in the others one that reads through
//      cp.async.bulk, so that each of the two ways is the first to read the new bytes. In half of the rounds another stream
//      writes 128 MiB meanwhile, again and again, which pushes the lines of step 1 out of the L2 of the GPU while the drive
//      writes. The drive is asked when that kernel runs, and the kernel ends when the drive is done. Else the round does not count.
//   5. The drive reads other experts into the cells. The waiting kernel compares W13 as soon as it is there, then W2.
//   6. Compared again after the L2 of the GPU was filled with other memory (bytes written out late would now lie over those
//      of the drive), and in half of the rounds each: by the next kernel, through cp.async.bulk, through a copy to device
//      memory, by the CPU.
// Every byte is compared with a copy of the expert that was read with pread. The judge (tests/block_judge.hpp) says whose
// bytes a wrong word has.
//
// Is the judge awake? In one of eight rounds one byte is changed before the GPU is told, in one of sixteen one expert is not
// read at all, so that the bytes of the GPU stay. Every look has to find exactly that, else the test fails.
//
// Exit code: 0 = no wrong byte and every plant found, 1 = a wrong byte or a plant that was not found, 2 = could not run, not
// every kind of round came, or a look did not get to every word in time, 3 = stopped early, 4 = the drive reported an error.
#include "ds41_tp2_doorbell_abi.hpp"
#include "ds41_tp2_experts_format.hpp"
#include "ds41_tp2_nvme_uring.hpp"
#include "ds41_tp2_split_moe.cuh"
#include "tests/block_judge.hpp"

#include <algorithm>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include <pthread.h>
#include <sched.h>
#include <sys/stat.h>
#include <unistd.h>

namespace tp2 = ds41::tp2;
namespace sp  = ds41::tp2_split_moe;
namespace bj  = block_judge;

namespace {

#define CK(x) do { const cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    std::fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); std::_Exit(2); } } while (0)
#define NEED(x) do { if (!(x)) { std::fprintf(stderr, "%s:%d cannot run: %s\n", __FILE__, __LINE__, #x); std::_Exit(2); } } while (0)

constexpr auto     kForm  = ds41::tp::expert_blob_form(tp2::compact_slot_layout(2304).stride_bytes);
constexpr size_t   kBlock = kForm.slot_bytes, kW13 = kForm.w13_block_bytes, kW2 = kForm.w2_block_bytes;
constexpr uint32_t kWords = kBlock / 16, kW13Words = kW13 / 16;
static_assert(kForm.compact && kBlock == 18100224 && kW13 + kW2 == kBlock && kBlock % 16 == 0 && kW13 % 16 == 0);
constexpr int      kMost      = 6;               // experts per round
constexpr uint64_t kFileStart = 1ull << 20;      // of the experts in the file
constexpr size_t   kNoise     = 128ull << 20;    // more than five times the L2 of the GPU (24 MiB)
constexpr int      kChunk     = 32768;           // of cp.async.bulk
constexpr long long kPatience = 50'000'000'000ll; // GPU clocks, 20 s and more: longer than the engine waits for the drive

// Words that the CPU and the GPU both see, each on lines of its own.
struct Words {
    alignas(256) uint64_t gpu_done;     // the GPU has written the cells of this round
    alignas(256) uint64_t wait_on;      // the waiting comparison kernel is running, on all SMs
    alignas(256) uint64_t w13_seq;
    alignas(256) uint64_t done_seq;
    alignas(256) uint32_t fault;        // the drive has failed: nobody waits any longer
    alignas(256) uint64_t noise_on;     // the other stream runs, on all SMs
    alignas(256) uint64_t noise_off;    // it has seen done_seq, on all SMs
    alignas(256) uint64_t noise_blocks; // completed block-sweeps of d_noise in this round
};

struct Cell {
    bj::Word*       block;
    const bj::Word* want;
    bj::Old         gpu, cpu;
};

__device__ __forceinline__ bj::Word load_word(const bj::Word* p) {
    const uint4 v = *reinterpret_cast<const uint4*>(p);
    return {static_cast<uint64_t>(v.y) << 32 | v.x, static_cast<uint64_t>(v.w) << 32 | v.z};
}

__device__ __forceinline__ void store_word(bj::Word* p, const bj::Word& w) {
    *reinterpret_cast<uint4*>(p) = make_uint4(static_cast<uint32_t>(w.a), static_cast<uint32_t>(w.a >> 32), static_cast<uint32_t>(w.b), static_cast<uint32_t>(w.b >> 32));
}

// The last block of the launch publishes: stores of all blocks, system fence, count, word with release.
__device__ __forceinline__ void publish(uint32_t* d_blocks, uint64_t* word, uint64_t seq) {
    __syncthreads();
    if (threadIdx.x != 0) return;
    tp2::abi_dev_fence_acq_rel_sys();
    if (atomicAdd(d_blocks, 1u) + 1u != gridDim.x) return;
    tp2::abi_dev_fence_acq_rel_sys();
    tp2::abi_dev_st_release_sys_u64(word, seq);
}

// Step 1. `word`: publish in the same kernel, null: later.
__global__ void write_kernel(const Cell* cells, int n, uint32_t* d_blocks, uint64_t* word, uint64_t seq) {
    const uint32_t threads = gridDim.x * blockDim.x, tid = blockIdx.x * blockDim.x + threadIdx.x;
    for (int k = 0; k < n; ++k) {
        const Cell c = cells[k];
        for (uint32_t i = tid; i < kWords; i += threads) store_word(c.block + i, bj::pattern(c.gpu.seed, i));
    }
    if (word != nullptr) publish(d_blocks, word, seq);
}

__global__ void read_kernel(const Cell* cells, int n, uint64_t* d_sink) {
    const uint32_t threads = gridDim.x * blockDim.x, tid = blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t x = 0;
    for (int k = 0; k < n; ++k) {
        const Cell c = cells[k];
        for (uint32_t i = tid; i < kWords; i += threads) { const bj::Word w = load_word(c.block + i); x ^= w.a + w.b; }
    }
    if (x == 0x1234567890ull) *d_sink = x;
}

__global__ void publish_kernel(uint32_t* d_blocks, uint64_t* word, uint64_t seq) { publish(d_blocks, word, seq); }

// Reads and writes `words` words, so that the L2 of the GPU holds dirty lines of this memory and of no other. With `w` again and again
// until the drive is done with round `seq`; says when it begins, publishes sweep progress, and says that it has seen the end.
// `d_blocks`: two counters (`noise_on`, `noise_off`).
__global__ void noise_kernel(bj::Word* p, uint32_t words, uint32_t* d_blocks, Words* w, uint64_t seq) {
    static_assert(sizeof(unsigned long long) == sizeof(uint64_t));
    __shared__ int s_state;
    enum { kGoOn, kDone, kGivenUp };
    const uint32_t threads = gridDim.x * blockDim.x, tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (w != nullptr) publish(d_blocks, &w->noise_on, seq);
    const long long start = clock64();
    for (int state = kGoOn; state == kGoOn;) {
        for (uint32_t i = tid; i < words; i += threads) { bj::Word x = load_word(p + i); ++x.a; store_word(p + i, x); }
        if (w == nullptr) return;
        __syncthreads();
        if (threadIdx.x == 0) {
            tp2::abi_dev_fence_acq_rel_sys();
            atomicAdd_system(reinterpret_cast<unsigned long long*>(&w->noise_blocks), 1ULL);
            const bool stop = tp2::abi_dev_ld_acquire_sys_u32(&w->fault) != 0 || clock64() - start > kPatience;
            s_state = tp2::abi_dev_ld_acquire_sys_u64(&w->done_seq) >= seq ? kDone : stop ? kGivenUp : kGoOn;
        }
        __syncthreads();
        state = s_state;
        __syncthreads();
        if (state == kDone) publish(d_blocks + 1, &w->noise_off, seq);
    }
}

__device__ __forceinline__ void hand_in(bj::Tally* d_out, const bj::Tally& t) {
    atomicAdd(&d_out->seen, t.seen);
    if (t.bad == 0) return;
    atomicAdd(&d_out->bad, t.bad);
    atomicAdd(&d_out->gpu, t.gpu);
    atomicAdd(&d_out->cpu, t.cpu);
    atomicXor(&d_out->xa, t.xa);
    atomicXor(&d_out->xb, t.xb);
    atomicMin(&d_out->first, t.first);
}

// All threads of the block wait. False: too long, or the drive has failed.
__device__ __forceinline__ bool wait_for(const uint64_t* word, uint64_t seq, const uint32_t* fault, bool* s_ok) {
    if (threadIdx.x == 0) {
        const long long start = clock64();
        bool ok = false;
        while (!(ok = tp2::abi_dev_ld_acquire_sys_u64(word) >= seq)) {
            if (tp2::abi_dev_ld_acquire_sys_u32(fault) != 0 || clock64() - start > kPatience) break;
        }
        *s_ok = ok;
    }
    __syncthreads();
    return *s_ok;
}

// Compares W13 as soon as w13_seq is there and W2 as soon as done_seq is, as the expert kernels do. `words` null: at once.
__global__ void check_kernel(const Cell* cells, int n, Words* words, uint32_t* d_blocks, uint64_t seq, bj::Tally* d_out) {
    __shared__ bool s_ok[2]; // one per wait: a fast warp may be at the second one while another still reads the first
    const uint32_t threads = gridDim.x * blockDim.x, tid = blockIdx.x * blockDim.x + threadIdx.x;
    bj::Tally t[kMost];
    const auto part = [&](uint32_t from, uint32_t to) {
        for (int k = 0; k < n; ++k) {
            const Cell c = cells[k];
            for (uint32_t i = from + tid; i < to; i += threads) bj::look(t[k], load_word(c.block + i), load_word(c.want + i), i, c.gpu, c.cpu);
        }
    };
    if (words != nullptr) publish(d_blocks, &words->wait_on, seq);
    // After a wait that failed nothing is counted: "not every word was looked at".
    if (words == nullptr || wait_for(&words->w13_seq, seq, &words->fault, &s_ok[0])) {
        part(0, kW13Words);
        if (words == nullptr || wait_for(&words->done_seq, seq, &words->fault, &s_ok[1])) part(kW13Words, kWords);
    }
    for (int k = 0; k < n; ++k) hand_in(d_out + k, t[k]);
}

// The same through the bulk copies that the prefill kernels use: another way from the memory to the shader. With `words` it
// waits as check_kernel does and is the first to read what the drive wrote.
__global__ void check_bulk_kernel(const Cell* cells, int n, Words* words, uint32_t* d_blocks, uint64_t seq, bj::Tally* d_out) {
    __shared__ bool s_ok[2];
    extern __shared__ __align__(128) uint8_t s_raw[];
    __shared__ __align__(8) uint64_t s_bar;
    bj::Word* const s_data = reinterpret_cast<bj::Word*>(s_raw);
    const uint32_t bar = static_cast<uint32_t>(__cvta_generic_to_shared(&s_bar)), to = static_cast<uint32_t>(__cvta_generic_to_shared(s_raw));
    if (threadIdx.x == 0) {
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(bar) : "memory");
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); // the copies are done by another unit, which has to see the barrier
    }
    __syncthreads();
    if (words != nullptr) publish(d_blocks, &words->wait_on, seq);
    uint32_t turn = 0;
    bool late = false; // a copy took too long. Then nothing more is counted: "not every word was looked at"
    bj::Tally t[kMost];
    for (int half = 0; half < 2 && !late; ++half) { // W13, then W2. The chunk with the end of W13 is looked at in two parts
        const size_t from = half == 0 ? 0 : kW13, to_here = half == 0 ? kW13 : kBlock;
        // After a wait that failed nothing is counted: "not every word was looked at".
        if (words != nullptr && !wait_for(half == 0 ? &words->w13_seq : &words->done_seq, seq, &words->fault, &s_ok[half])) break;
        // The copies are done by another unit: they have to see all that was in memory when the word came.
        if (threadIdx.x == 0) asm volatile("fence.proxy.async.global;" ::: "memory");
        for (int k = 0; k < n && !late; ++k) {
            const Cell c = cells[k];
            for (size_t chunk = static_cast<size_t>(blockIdx.x) * kChunk; chunk < kBlock; chunk += static_cast<size_t>(gridDim.x) * kChunk) {
                const size_t at = max(chunk, from), end = min(chunk + kChunk, to_here);
                if (at >= end) continue;
                const uint32_t bytes = static_cast<uint32_t>(end - at);
                if (threadIdx.x == 0) {
                    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory");
                    asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                                 :: "r"(to), "l"(reinterpret_cast<const uint8_t*>(c.block) + at), "r"(bytes), "r"(bar) : "memory");
                }
                uint32_t there = 0;
                for (const long long start = clock64(); there == 0 && clock64() - start < kPatience;) {
                    asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }"
                                 : "=r"(there) : "r"(bar), "r"(turn & 1u) : "memory");
                }
                if (__syncthreads_or(there == 0)) { late = true; break; }
                ++turn;
                const uint32_t first = static_cast<uint32_t>(at / 16);
                for (uint32_t i = threadIdx.x; i < bytes / 16; i += blockDim.x) {
                    bj::look(t[k], load_word(s_data + i), load_word(c.want + first + i), first + i, c.gpu, c.cpu);
                }
                asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); // the next copy may overwrite s_raw only behind the reads above
                __syncthreads();
            }
        }
    }
    for (int k = 0; k < n; ++k) hand_in(d_out + k, t[k]);
}

volatile std::sig_atomic_t g_stop = 0;

long available_mib() {
    long kib = 0;
    char line[128];
    if (std::FILE* f = std::fopen("/proc/meminfo", "r")) {
        while (std::fgets(line, sizeof line, f)) if (std::sscanf(line, "MemAvailable: %ld", &kib) == 1) break;
        std::fclose(f);
    }
    return kib >> 10;
}

template <class T> T* on_device(size_t n) { T* p = nullptr; CK(cudaMalloc(&p, n * sizeof(T))); return p; }
template <class T> T* on_host(size_t n) {
    T* p = nullptr;
    CK(cudaHostAlloc(&p, n * sizeof(T), cudaHostAllocMapped));
    std::memset(static_cast<void*>(p), 0, n * sizeof(T));
    return p;
}

enum Writer { kStores, kEngineCopy, kMemcpy };
enum Look { kWaiting, kWaitingBulk, kNextKernel, kBulk, kAfterFlush, kDeviceCopy, kCpu, kLooks };
const char* const kLookName[kLooks] = {"waiting kernel", "waiting cp.async.bulk", "next kernel", "cp.async.bulk", "after the L2 was filled", "copy to device memory", "CPU"};

struct Round { // what a round did, for the counts and for messages
    int  n = 0;
    int  writer = 0, by_word = 0, cpu = 0, read = 0, noise = 0;
    std::string text() const {
        static const char* const w[] = {"stores", "engine copy", "memcpy"};
        static const char* const c[] = {"idle", "reads", "writes"};
        return std::string("GPU ") + w[writer] + (read ? " + read" : "") + ", " + (by_word ? "word" : "stream wait") + ", CPU " + c[cpu] + (noise ? ", noise" : "");
    }
};

} // namespace

int main(int argc, char** argv) {
    std::string path = std::string(std::getenv("HOME") ? std::getenv("HOME") : ".") + "/ds41-compact-tp1/rank0.experts.bin";
    double seconds = 240.0;
    long   rounds  = 1L << 40;
    int    n_cells = 24, n_refs = 40;
    unsigned seed  = 1226;
    for (int i = 1; i + 1 < argc; i += 2) {
        const std::string a = argv[i];
        if (a == "--path") path = argv[i + 1];
        else if (a == "--seconds") seconds = std::atof(argv[i + 1]);
        else if (a == "--rounds") rounds = std::atol(argv[i + 1]);
        else if (a == "--cells") n_cells = std::atoi(argv[i + 1]);
        else if (a == "--experts") n_refs = std::atoi(argv[i + 1]);
        else if (a == "--seed") seed = static_cast<unsigned>(std::atoi(argv[i + 1]));
        else { std::fprintf(stderr, "unknown: %s\n", a.c_str()); return 2; }
    }
    if (n_cells < kMost + 1 || n_cells * kBlock > (1ull << 30) || n_refs < kMost + 1 || n_refs > 128) { std::fprintf(stderr, "--cells 7 to 59, --experts 7 to 128\n"); return 2; }
    std::signal(SIGTERM, [](int) { g_stop = 1; });
    std::signal(SIGINT, [](int) { g_stop = 1; });

    const long need_mib = static_cast<long>((n_cells + 2 * n_refs + kMost) * kBlock + 2 * kNoise >> 20) + 512;
    const long have_mib = available_mib();
    std::printf("memory: %ld MiB available, the test takes %ld\n", have_mib, need_mib);
    if (have_mib - need_mib < 8192) { std::fprintf(stderr, "less than 8 GiB would stay free, not started\n"); return 2; }

#if defined(__linux__)
    { // the core of the drive thread of the engine
        cpu_set_t one;
        CPU_ZERO(&one);
        CPU_SET(static_cast<int>(sysconf(_SC_NPROCESSORS_ONLN)) - 1, &one);
        (void)pthread_setaffinity_np(pthread_self(), sizeof one, &one);
    }
#endif
    const char* const blocking = std::getenv("CUDA_LAUNCH_BLOCKING"); // then the kernel that waits for the drive would never let the drive start
    if (blocking != nullptr && std::atoi(blocking) != 0) { std::fprintf(stderr, "not with CUDA_LAUNCH_BLOCKING\n"); return 2; }
    CK(cudaSetDevice(0));
    cudaDeviceProp prop{};
    CK(cudaGetDeviceProperties(&prop, 0));
    const int sms = prop.multiProcessorCount;
    cudaStream_t s = nullptr, side = nullptr;
    CK(cudaStreamCreate(&s));
    CK(cudaStreamCreate(&side));

    // The file and the reference of some experts, read once without the ring.
    bool direct = false;
    const int fd = tp2::open_experts_file_direct(path, false, &direct);
    if (fd < 0 || !direct) { std::fprintf(stderr, "cannot open %s with O_DIRECT\n", path.c_str()); return 2; }
    struct stat st{};
    tp2::ExpbValidateOptions of_one;
    of_one.expected_world_size                = 1u;
    of_one.require_canonical_offload_geometry = true;
    tp2::Ds41ExpbIndex index;
    std::string        why;
    if (!tp2::load_expb_index(path, index, of_one, &why)) { std::fprintf(stderr, "%s: %s\n", path.c_str(), why.c_str()); return 2; }
    if (index.hdr.data_offset != kFileStart || index.hdr.blob_stride_bytes != kBlock || index.hdr.num_layers != 40u || index.hdr.experts_per_layer != 384u) {
        std::fprintf(stderr, "%s has another form than the compact one for one Spark\n", path.c_str()); return 2; }
    alignas(tp2::kExpbPageBytes) uint8_t page0[tp2::kExpbPageBytes]; // the file that is read below, not the one that has its name by now
    NEED(pread(fd, page0, sizeof(page0), 0) == static_cast<ssize_t>(sizeof(page0)) && std::memcmp(page0, &index.hdr, sizeof(index.hdr)) == 0);
    NEED(fstat(fd, &st) == 0 && static_cast<uint64_t>(st.st_size) >= kFileStart + 40ull * 384 * kBlock);
    std::mt19937_64 rng(seed);
    std::vector<uint64_t> at_file; // of the experts used
    while (static_cast<int>(at_file.size()) < n_refs) {
        const uint64_t at = kFileStart + (rng() % (40 * 384)) * kBlock;
        if (std::find(at_file.begin(), at_file.end(), at) == at_file.end()) at_file.push_back(at);
    }
    uint8_t* h_ref = nullptr;
    NEED(posix_memalign(reinterpret_cast<void**>(&h_ref), 4096, n_refs * kBlock) == 0);
    for (int e = 0; e < n_refs; ++e) {
        for (size_t done = 0; done < kBlock;) {
            const ssize_t got = pread(fd, h_ref + e * kBlock + done, kBlock - done, static_cast<off_t>(at_file[e] + done));
            if (got <= 0 || got % 4096 != 0) { std::fprintf(stderr, "cannot read the experts file\n"); return 4; }
            done += static_cast<size_t>(got);
        }
    }
    uint8_t* const d_ref = on_device<uint8_t>(n_refs * kBlock);
    CK(cudaMemcpy(d_ref, h_ref, n_refs * kBlock, cudaMemcpyHostToDevice));
    const auto h_expert = [&](int e) { return reinterpret_cast<const bj::Word*>(h_ref + e * kBlock); };
    const auto d_expert = [&](int e) { return reinterpret_cast<const bj::Word*>(d_ref + e * kBlock); };

    // The cells, and the ring with the settings of the decode ring in src/runtime/22_init_lifecycle.cuh.
    tp2::Tp2HostNumaSlab cells, pad;
    NEED(cells.alloc(n_cells * kBlock, true, true) && cells.is_cuda_vmm());
    NEED(pad.alloc(tp2::kPageBytes, true, true));
    std::vector<tp2::RegisteredBufDesc> bufs = {{cells.data(), (cells.requested_bytes() + tp2::kPageBytes - 1) / tp2::kPageBytes * tp2::kPageBytes},
                                                {pad.data(), pad.requested_bytes()}};
    tp2::Tp2NvmeEngineConfig cfg{};
    cfg.enable_apst_keepalive = true;
    cfg.apst_keepalive_ms     = tp2::kApstKeepaliveMs;
    cfg.drive                 = tp2::read_drive_command_map(fd);
    cfg.align_bytes           = tp2::resolve_aligned_reads(1, std::getenv("DS41_OFFLOAD_ALIGNED_READS"), cfg.drive);
    if (tp2::resolve_read_ahead_tail(std::getenv("DS41_OFFLOAD_READ_AHEAD_TAIL"), true)) cfg.read_ahead_chunks = tp2::kReadAheadTailChunks;
    tp2::NvmeArbiter arbiter;
    tp2::Tp2NvmeUringEngine drive;
    if (!drive.init(cfg, tp2::create_linux_uring_backend(), bufs, 1, pad.data(), fd, fd, &arbiter)) { std::fprintf(stderr, "no io_uring ring\n"); return 2; }
    std::printf("ring: %u KiB per drive command, %s reads, %d cells of %zu bytes at %p, %d experts of %s, %d SMs, seed %u\n",
                cfg.drive.command_bytes / 1024u, cfg.align_bytes ? "aligned" : "plain", n_cells, kBlock, cells.data(), n_refs, path.c_str(), sms, seed);

    Words* const w = on_host<Words>(1);
    Cell* const  table = on_host<Cell>(2 * kMost); // cells, then their copies in device memory
    uint32_t* const h_fault = on_host<uint32_t>(1);
    bj::Tally* const d_tally = on_device<bj::Tally>(2 * kMost);
    bj::Tally* const h_tally = on_host<bj::Tally>(2 * kMost), * const h_clear = on_host<bj::Tally>(kMost);
    for (int k = 0; k < kMost; ++k) h_clear[k] = bj::Tally{};
    uint32_t* const d_words = on_device<uint32_t>(8);
    uint64_t* const d_sink  = on_device<uint64_t>(1);
    uint8_t* const  d_copy  = on_device<uint8_t>(kMost * kBlock);
    bj::Word *const d_noise = on_device<bj::Word>(kNoise / 16), *const d_fill = on_device<bj::Word>(kNoise / 16);
    CK(cudaMemset(d_noise, 0, kNoise));
    CK(cudaMemset(d_fill, 0, kNoise));

    std::vector<int> in_cell(n_cells, -1), order(n_cells);
    for (int i = 0; i < n_cells; ++i) order[i] = i;
    long   did[3][2][3][2][2] = {}, looks[kLooks] = {}, flipped = 0, skipped = 0, blocks = 0, not_waited = 0, not_beside = 0, io_rounds = 0;
    bool   stuck = false; // a look did not get to every word
    int    wrong = 0;
    double drive_ms = 0.0;
    uint64_t bytes_seen = 0, scanned = 0;
    using clk = std::chrono::steady_clock;
    const auto since = [](clk::time_point t) { return std::chrono::duration<double>(clk::now() - t).count(); };
    const auto start = clk::now();
    long r = 0;
    for (; r < rounds && !g_stop && since(start) < seconds && wrong < 10 && !stuck; ++r) {
        const uint64_t seq = static_cast<uint64_t>(r) + 1;
        Round a;
        a.n       = 1 + static_cast<int>(rng() % kMost);
        a.writer  = static_cast<int>(rng() % 3);
        a.by_word = static_cast<int>(rng() % 2);
        a.cpu     = static_cast<int>(rng() % 3);
        a.read    = static_cast<int>(rng() % 2);
        a.noise   = static_cast<int>(rng() % 2);
        const Look first_look = rng() % 2 ? kWaitingBulk : kWaiting;
        // Every second round takes the cells of the round before again.
        if (r % 2 == 0) std::shuffle(order.begin(), order.end(), rng);
        int want[kMost], gave[kMost];
        for (int k = 0; k < a.n; ++k) {
            do want[k] = static_cast<int>(rng() % n_refs); while (want[k] == in_cell[order[k]] || std::find(want, want + k, want[k]) != want + k);
            do gave[k] = static_cast<int>(rng() % n_refs); while (gave[k] == want[k]);
            Cell& c = table[k];
            c.block = reinterpret_cast<bj::Word*>(cells.bytes_ptr() + order[k] * kBlock);
            c.want  = d_expert(want[k]);
            c.gpu   = a.writer == kStores ? bj::Old{nullptr, seq * 16 + k + 1} : bj::Old{d_expert(gave[k]), 0};
            c.cpu   = a.cpu == 2 ? bj::Old{nullptr, (seq * 16 + k + 1) << 32} : bj::Old{};
            table[kMost + k] = c;
            table[kMost + k].block = reinterpret_cast<bj::Word*>(d_copy + k * kBlock);
        }
        std::vector<bj::Expect> expect(a.n, bj::Expect{kWords});
        const bool skip = r % 16 == 3 && a.n > 1, flip = !skip && r % 8 == 1;
        size_t flip_at = 0;
        int    flip_in = 0;
        uint8_t flip_by = 0;
        if (flip) {
            flip_in = static_cast<int>(rng() % a.n);
            flip_at = r % 16 == 1 ? rng() % kW13 : kW13 + rng() % kW2;
            const size_t i = flip_at / 16;
            const bj::Old gpu = a.writer == kStores ? table[flip_in].gpu : bj::Old{h_expert(gave[flip_in]), 0};
            flip_by = bj::plant(h_expert(want[flip_in])[i], i, static_cast<int>(flip_at % 16), static_cast<int>(rng() % 8), gpu, table[flip_in].cpu);
            expect[flip_in].flipped = static_cast<uint32_t>(i);
            reinterpret_cast<uint8_t*>(&expect[flip_in].flip)[flip_at % 16] = flip_by;
        }
        if (skip) {
            bj::Expect& e = expect[a.n - 1];
            e.skipped = true;
            e.by_cpu  = a.cpu == 2;
            if (a.writer != kStores && a.cpu != 2) {
                for (uint32_t i = 0; i < kWords; ++i) e.alike += bj::same(h_expert(want[a.n - 1])[i], h_expert(gave[a.n - 1])[i]);
            }
        }

        // 1. The GPU writes, and 2. says so.
        CK(cudaMemsetAsync(d_words, 0, 8 * sizeof(uint32_t), s));
        const bool in_kernel = a.by_word && !a.read && a.writer == kStores; // no kernel boundary between the stores and the word
        if (a.writer == kStores) write_kernel<<<sms, 256, 0, s>>>(table, a.n, d_words, in_kernel ? &w->gpu_done : nullptr, seq);
        CK(cudaGetLastError());
        for (int k = 0; k < a.n && a.writer != kStores; ++k) {
            uint8_t* const to = reinterpret_cast<uint8_t*>(table[k].block);
            uint8_t* const from = d_ref + gave[k] * kBlock;
            if (a.writer == kEngineCopy) {
                CK(sp::launch_tp2_fill_resident_slot(tp2::make_slot_ref(to, true), tp2::make_slot_ref(from, true), kBlock, d_words + 1, h_fault, sms, s));
            } else {
                CK(cudaMemcpyAsync(to, from, kBlock, cudaMemcpyDefault, s));
            }
        }
        if (a.read) read_kernel<<<sms, 256, 0, s>>>(table, a.n, d_sink);
        if (a.by_word && !in_kernel) publish_kernel<<<sms, 32, 0, s>>>(d_words, &w->gpu_done, seq);
        CK(cudaGetLastError());
        const auto look_later = [&](Look how) { // on stream s
            CK(cudaMemcpyAsync(d_tally, h_clear, a.n * sizeof(bj::Tally), cudaMemcpyHostToDevice, s));
            const Cell* const t       = how == kDeviceCopy ? table + kMost : table;
            const bool        waiting = (how == kWaiting || how == kWaitingBulk);
            if (how == kBulk || how == kWaitingBulk) {
                check_bulk_kernel<<<sms, 256, kChunk, s>>>(t, a.n, waiting ? w : nullptr, waiting ? d_words + 2 : nullptr, seq, d_tally);
            } else {
                check_kernel<<<sms, 256, 0, s>>>(t, a.n, waiting ? w : nullptr, waiting ? d_words + 2 : nullptr, seq, d_tally);
            }
            CK(cudaGetLastError());
            CK(cudaMemcpyAsync(h_tally, d_tally, a.n * sizeof(bj::Tally), cudaMemcpyDeviceToHost, s));
        };
        if (a.by_word) {
            look_later(first_look); // the drive is not told to wait for anything but the word
            const auto t0 = clk::now();
            while (tp2::abi_host_load_acquire_u64(&w->gpu_done) < seq) {
                if (since(t0) > 10.0) { std::fprintf(stderr, "round %ld: the GPU does not answer: %s\n", r, cudaGetErrorString(cudaStreamQuery(s))); std::_Exit(2); }
            }
        } else {
            CK(cudaStreamSynchronize(s));
            look_later(first_look);
        }

        // 3. The CPU caches.
        for (int k = 0; k < a.n && a.cpu != 0; ++k) {
            volatile uint64_t* const p = reinterpret_cast<volatile uint64_t*>(table[k].block);
            if (a.cpu == 1) {
                for (size_t i = 0; i < kBlock / 8; i += 8) scanned += p[i];
            } else {
                for (uint32_t i = 0; i < kWords; ++i) table[k].block[i] = bj::pattern(table[k].cpu.seed, i);
            }
        }
        // 4. Waiting comparison kernel entry and other work of the GPU while the drive writes.
        bool waited = false; // did the waiting comparison kernel enter on all SMs before reads started?
        {
            const auto t0 = clk::now();
            while (!(waited = tp2::abi_host_load_acquire_u64(&w->wait_on) >= seq) && since(t0) < 2.0) {}
        }
        bool     beside       = false; // did noise run with observed sweep progress from before reads until done_seq?
        uint64_t noise_before = 0ULL;
        if (a.noise) {
            tp2::abi_host_store_release_u64(&w->noise_blocks, 0ULL);
            noise_kernel<<<sms, 256, 0, side>>>(d_noise, kNoise / 16, d_words + 4, w, seq);
            CK(cudaGetLastError());
            const auto t0 = clk::now();
            while (!(beside = tp2::abi_host_load_acquire_u64(&w->noise_on) >= seq) && since(t0) < 2.0) {}
            noise_before = tp2::abi_host_load_acquire_u64(&w->noise_blocks);
        }

        // 5. The drive.
        tp2::ExpertReadOp ops[kMost];
        const uint32_t n_ops = static_cast<uint32_t>(a.n - (skip ? 1 : 0));
        for (uint32_t k = 0; k < n_ops; ++k) {
            ops[k].file_offset = at_file[want[k]];
            ops[k].dst         = table[k].block;
            ops[k].byte_len    = static_cast<uint32_t>(kBlock);
            ops[k].buf_index   = 0;
            ops[k].slot_tag    = k;
        }
        const auto plant = [&] { reinterpret_cast<volatile uint8_t*>(table[flip_in].block)[flip_at] ^= flip_by; };
        double w13_pub_s = 0.0;
        const auto t1 = clk::now();
        const bool ok = drive.read_experts_role_major_sync(ops, n_ops, [&] {
            const auto t_cb = clk::now();
            if (flip && flip_at < kW13) plant();
            tp2::abi_host_to_gpu_dma_fence();
            tp2::abi_host_store_release_u64(&w->w13_seq, seq);
            w13_pub_s += since(t_cb);
        }, static_cast<uint32_t>(kW13), static_cast<uint32_t>(kW2));
        const double io_s = since(t1);
        if (!ok) {
            __atomic_store_n(&w->fault, 1u, __ATOMIC_RELEASE);
            std::fprintf(stderr, "round %ld: the drive reports error %u\n", r, static_cast<unsigned>(drive.last_fault_code()));
            (void)cudaDeviceSynchronize();
            std::_Exit(4);
        }
        const uint64_t noise_after_io = a.noise ? tp2::abi_host_load_acquire_u64(&w->noise_blocks) : 0ULL;
        if (flip && flip_at >= kW13) plant();
        tp2::abi_host_to_gpu_dma_fence();
        tp2::abi_host_store_release_u64(&w->done_seq, seq);
        if (!flip && !skip) {
            drive_ms += std::max(0.0, io_s - w13_pub_s) * 1e3;
            ++io_rounds;
        }
        for (int k = 0; k < a.n; ++k) in_cell[order[k]] = want[k];

        // 6. The looks.
        bool did_look[kLooks] = {};
        const auto judge = [&](Look how) {
            did_look[how] = true;
            for (int k = 0; k < a.n; ++k) {
                bytes_seen += static_cast<uint64_t>(h_tally[k].seen) * 16;
                if (h_tally[k].seen != kWords && (h_tally[k].bad == 0 || skip || flip)) { // nothing is known about the rest: neither right nor wrong
                    std::printf("NOT LOOKED AT round %ld, cell %d (%d of %d), %s: %u of %u words | %s\n", r, order[k], k, a.n, kLookName[how], h_tally[k].seen, kWords, a.text().c_str());
                    stuck = true;
                    continue;
                }
                const char* const v = bj::verdict(h_tally[k], expect[k]);
                if (v == nullptr) continue;
                ++wrong;
                std::printf("WRONG round %ld, cell %d (%d of %d), %s: %s | words: %u seen, %u bad, %u of the GPU, %u of the CPU, first %u%s | %s\n",
                            r, order[k], k, a.n, kLookName[how], v, h_tally[k].seen, h_tally[k].bad, h_tally[k].gpu, h_tally[k].cpu, h_tally[k].first,
                            h_tally[k].first < kW13Words ? " (W13)" : " (W2 or none)", a.text().c_str());
                std::fflush(stdout);
            }
        };
        const auto look = [&](Look how) { look_later(how); CK(cudaStreamSynchronize(s)); judge(how); };
        CK(cudaStreamSynchronize(s));
        judge(first_look);
        const unsigned more = static_cast<unsigned>(rng());
        const bool all = skip || flip || wrong != 0;
        if (all || (more & 1u)) look(kNextKernel);
        if (all || (more & 2u)) look(kBulk);
        noise_kernel<<<sms, 256, 0, s>>>(d_fill, kNoise / 16, nullptr, nullptr, 0);
        CK(cudaGetLastError());
        CK(cudaStreamSynchronize(side));
        beside = beside && noise_after_io >= noise_before + static_cast<uint64_t>(sms) &&
                 tp2::abi_host_load_acquire_u64(&w->noise_off) >= seq;
        look(kAfterFlush);
        if (all || (more & 4u)) {
            for (int k = 0; k < a.n; ++k) CK(cudaMemcpyAsync(d_copy + k * kBlock, table[k].block, kBlock, cudaMemcpyDefault, s));
            look(kDeviceCopy);
        }
        if (all || (more & 8u)) {
            for (int k = 0; k < a.n; ++k) {
                const bj::Word* const good = h_expert(want[k]);
                bj::Old gpu = table[k].gpu;
                if (gpu.block) gpu.block = h_expert(gave[k]);
                h_tally[k] = bj::Tally{};
                const bool differs = !all && std::memcmp(table[k].block, good, kBlock) != 0;
                if (all || differs) {
                    const volatile uint64_t* const now = reinterpret_cast<const volatile uint64_t*>(table[k].block);
                    for (uint32_t i = 0; i < kWords; ++i) {
                        const bj::Word got{now[2 * i], now[2 * i + 1]}; // each word is read once
                        bj::look(h_tally[k], got, good[i], i, gpu, table[k].cpu);
                    }
                    if (differs && h_tally[k].bad == 0) { // the second time all was right, but the first time it was not
                        ++wrong;
                        std::printf("WRONG round %ld, cell %d (%d of %d), CPU: a difference that was gone when it was looked at again | %s\n", r, order[k], k, a.n, a.text().c_str());
                    }
                } else {
                    h_tally[k].seen = kWords;
                }
            }
            judge(kCpu);
        }
        if (*h_fault != 0) { std::fprintf(stderr, "round %ld: the copy kernel reports %u\n", r, *h_fault); std::_Exit(2); }
        const bool noise_ok  = !a.noise || beside;
        const bool qualified = waited && noise_ok;
        if (qualified) {
            ++did[a.writer][a.by_word][a.cpu][a.read][a.noise];
            for (int i = 0; i < kLooks; ++i) if (did_look[i]) ++looks[i];
            if (flip) ++flipped;
            if (skip) ++skipped;
        } else {
            if (!waited) ++not_waited;
            if (!noise_ok) ++not_beside;
        }
        blocks += n_ops;
        if (r % 1000 == 999) {
            std::printf("%6.0f s: %ld rounds, %ld blocks, %d wrong, %ld MiB available\n", since(start), r + 1, blocks, wrong, available_mib());
            std::fflush(stdout);
            if (available_mib() < 6500) { std::printf("memory runs out, stopped\n"); ++r; break; }
        }
    }
    const double took  = since(start);
    const bool   cut   = r < rounds && took < seconds && wrong == 0 && !stuck; // stopped from outside, or for want of memory
    CK(cudaDeviceSynchronize());
    drive.shutdown();
    if (drive.buffers_quarantined()) { // the drive may still write there, so nothing may be freed
        std::fprintf(stderr, "the drive did not give its memory back\n");
        std::_Exit(2);
    }

    int never = 0, sorts = 0;
    for (int a = 0; a < 3; ++a) for (int b = 0; b < 2; ++b) for (int c = 0; c < 3; ++c) for (int d = 0; d < 2; ++d) for (int e = 0; e < 2; ++e) { ++sorts; never += did[a][b][c][d][e] == 0; }
    std::printf("\n%.0f s, %ld rounds, %ld blocks written by the drive over blocks of the GPU, %.1f ms of drive per clean round, %.1f TB compared (scan %llu)\n",
                took, r, blocks, io_rounds ? drive_ms / static_cast<double>(io_rounds) : 0.0, static_cast<double>(bytes_seen) / 1e12, static_cast<unsigned long long>(scanned & 1));
    std::printf("looks:");
    for (int i = 0; i < kLooks; ++i) std::printf(" %s %ld%s", kLookName[i], looks[i], i + 1 < kLooks ? "," : "\n");
    long by[5][3] = {};
    for (int a = 0; a < 3; ++a) for (int b = 0; b < 2; ++b) for (int c = 0; c < 3; ++c) for (int d = 0; d < 2; ++d) for (int e = 0; e < 2; ++e) {
        const long x = did[a][b][c][d][e];
        by[0][a] += x; by[1][b] += x; by[2][c] += x; by[3][d] += x; by[4][e] += x;
    }
    std::printf("rounds: GPU stores %ld, engine copy %ld, memcpy %ld | stream wait %ld, word %ld | CPU idle %ld, reads %ld, writes %ld | read by a kernel %ld | noise %ld | %d of %d mixes never came\n",
                by[0][0], by[0][1], by[0][2], by[1][0], by[1][1], by[2][0], by[2][1], by[2][2], by[3][1], by[4][1], never, sorts);
    std::printf("planted (qualified): %ld wrong bytes, %ld blocks that were not read. Rounds excluded: %ld waiting kernel not entered, %ld noise did not overlap with progress\n",
                flipped, skipped, not_waited, not_beside);
    const bool enough = !stuck && flipped > 0 && skipped > 0 && never == 0 && *std::min_element(looks, looks + kLooks) > 0;
    std::printf("%s\n", wrong ? "FAIL" : stuck ? "NOT EVERY WORD WAS LOOKED AT IN TIME: no wrong byte so far" : cut ? "STOPPED EARLY: no wrong byte so far" : enough ? "PASS: no old byte came back, every plant was found" : "NOT ENOUGH ROUNDS: no wrong byte so far");
    return wrong ? 1 : cut ? 3 : enough ? 0 : 2;
}
