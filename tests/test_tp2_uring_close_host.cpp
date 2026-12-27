// The Linux io_uring backend of the expert reads against a kernel that this file plays: reads that never end, not even
// cancelled. Their memory must be marked as lost to the caller, and the end must not wait for them.
#if defined(__linux__)
#include <cstring>
#include <fcntl.h>
#include <linux/io_uring.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>

template <typename... Args>
long played_syscall(long nr, Args... args);
#define syscall played_syscall // every system call of the backend, and only of it
#include "../src/tp2_expert_offload.cpp"
#undef syscall

using namespace ds41::tp2;

#define CLOSE_CHECK(cond) do { if (!(cond)) { std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, #cond); std::abort(); } } while (0)

struct Played {
    int      ring = -1;
    uint32_t entries = 0u;
    uint8_t* mem = nullptr; // SQ and CQ ring; the requests lie at IORING_OFF_SQES
    bool     reads_end = true;
    uint32_t open_reads = 0u, unregisters = 0u;
    size_t   bytes() const { return IORING_OFF_SQES + entries * sizeof(io_uring_sqe); }
    uint32_t& word(uint32_t at) { return *reinterpret_cast<uint32_t*>(mem + at); }
} g_kernel;
constexpr uint32_t kSqHead = 0u, kSqTail = 64u, kSqMask = 128u, kCqHead = 192u, kCqTail = 256u, kCqMask = 320u, kArray = 4096u, kCqes = 8192u;

long setup(uint32_t entries, io_uring_params* p) {
    Played& k = g_kernel;
    k.entries = entries;
    k.ring    = ::memfd_create("ring", 0u);
    CLOSE_CHECK(k.ring >= 0 && ::ftruncate(k.ring, static_cast<off_t>(k.bytes())) == 0);
    void* const mem = ::mmap(nullptr, k.bytes(), PROT_READ | PROT_WRITE, MAP_SHARED, k.ring, 0);
    CLOSE_CHECK(mem != MAP_FAILED);
    k.mem = static_cast<uint8_t*>(mem);
    k.word(kSqMask) = k.word(kCqMask) = entries - 1u;
    p->sq_entries = p->cq_entries = entries;
    p->features   = IORING_FEAT_EXT_ARG | IORING_FEAT_SINGLE_MMAP;
    p->sq_off.head = kSqHead; p->sq_off.tail = kSqTail; p->sq_off.ring_mask = kSqMask; p->sq_off.array = kArray;
    p->cq_off.head = kCqHead; p->cq_off.tail = kCqTail; p->cq_off.ring_mask = kCqMask; p->cq_off.cqes  = kCqes;
    return k.ring;
}

long enter(uint32_t submit) {
    Played& k = g_kernel;
    for (uint32_t i = 0u; i < submit; ++i) {
        const auto& e = reinterpret_cast<const io_uring_sqe*>(k.mem + IORING_OFF_SQES)[k.word(kSqHead)++ & (k.entries - 1u)];
        if (e.opcode == IORING_OP_READ_FIXED && !k.reads_end) { ++k.open_reads; continue; }
        auto& c = reinterpret_cast<io_uring_cqe*>(k.mem + kCqes)[k.word(kCqTail)++ & (k.entries - 1u)];
        c.user_data = e.user_data;
        c.res       = static_cast<int32_t>(e.len);
    }
    if (submit == 0u && k.word(kCqHead) == k.word(kCqTail)) { ::usleep(1000); errno = ETIME; return -1; }
    return submit;
}

template <typename... Args>
long played_syscall(long nr, Args... args) {
    if constexpr (sizeof...(Args) == 2) {
        if (nr == __NR_io_uring_setup) return setup(args...);
    } else if constexpr (sizeof...(Args) == 4) { // register: files and buffers
        const uint32_t opcode = static_cast<uint32_t>(std::get<1>(std::make_tuple(args...)));
        if (opcode != IORING_UNREGISTER_BUFFERS && opcode != IORING_UNREGISTER_FILES) return 0;
        CLOSE_CHECK(g_kernel.open_reads == 0u); // Linux 6.12 would wait here until the reads end
        ++g_kernel.unregisters;
        return 0;
    } else if constexpr (sizeof...(Args) == 6) {
        if (nr == __NR_io_uring_enter) return enter(static_cast<uint32_t>(std::get<1>(std::make_tuple(args...))));
    }
    std::fprintf(stderr, "system call %ld is not played\n", nr);
    std::abort();
}

int main() {
    Tp2HostNumaSlab slab;
    CLOSE_CHECK(slab.alloc(64u * kPageBytes, true));
    for (const bool ends : {true, false}) {
        for (const bool cancel_first : {false, true}) { // the end of the engine, and a fault
            g_kernel           = Played{};
            g_kernel.reads_end = ends;
            auto backend = create_linux_uring_backend();
            UringBackendConfig cfg{};
            cfg.ring_entries = 64u;
            CLOSE_CHECK(backend->init(cfg, {{slab.data(), slab.alloc_bytes()}}, 0));
            UringReadSqe read{};
            read.dst = slab.data();
            read.len = kPageBytes;
            NvmeFaultCode fault = NvmeFaultCode::None;
            CLOSE_CHECK(backend->submit_sqes(&read, 1u, fault) && !backend->buffers_quarantined());
            if (cancel_first) backend->cancel_all_inflight();
            backend->close_ring();
            CLOSE_CHECK(!backend->is_open() && backend->buffers_quarantined() == !ends);
            CLOSE_CHECK(g_kernel.unregisters == (ends ? 2u : 0u));
            ::munmap(g_kernel.mem, g_kernel.bytes());
        }
    }
    std::printf("PASS: test_tp2_uring_close_host\n");
    return 0;
}
#else
#include <cstdio>
int main() {
    std::printf("SKIP: test_tp2_uring_close_host needs Linux\n");
    return 0;
}
#endif
