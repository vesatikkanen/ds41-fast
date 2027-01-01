#include "ds41_vmm_loader.hpp"
#include "ds41_gb10_display_carveout.hpp"
#include "ds41_host_pretouch.hpp"
#include "ds41_sha256.hpp"
#include "ds41_vision_nvme_offload.hpp"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <mutex>
#include <new>
#include <string_view>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#if defined(DS41_CUDA_MALLOC_SLAB)
#include <cuda_runtime_api.h>
#endif

namespace ds41::pack {

namespace {

// `layers.<L>.ffn.experts.*`, the only tensors that a split pack (W=1 or W=2) moves to `rank{r}.experts.bin`. The
// section does not tell: the drafter's `mtp.<L>.ffn.experts.*` stay in the pack and are SEC_MOE_EXPERTS too.
bool is_main_layer_routed_expert(const TensorEntry& e) noexcept {
    const std::string_view name(e.name, strnlen(e.name, sizeof(e.name)));
    return name.substr(0, 7) == "layers." && name.find(".ffn.experts.") != std::string_view::npos;
}

// The layer in which decode steps read a tensor. Of the embedding table they read a few rows, and the image encoder not at all.
int read_in_layer(const TensorEntry& e, bool with_experts) {
    namespace pk = ds41::page_kinds;
    const std::string_view name(e.name, strnlen(e.name, sizeof(e.name)));
    const bool layer = name.rfind("layers.", 0) == 0, expert = e.section == SEC_MOE_EXPERTS;
    const int  block = expert ? pk::kBlock : 0;
    if ((expert && !with_experts) || e.section == SEC_VISION_VIT || name == "embed.weight") return pk::kCold;
    if (!layer) return block + pk::kDraft;
    int    l = 0;
    size_t i = 7;
    for (; i < name.size() && name[i] >= '0' && name[i] <= '9' && l < pk::kLayers; ++i) l = l * 10 + (name[i] - '0');
    return i > 7 && i < name.size() && name[i] == '.' && l < pk::kLayers ? block + l : pk::kCold;
}

#if defined(DS41_CUDA_MALLOC_SLAB)
struct DeviceSlab {
    void* p = nullptr;
    void (*give_back)(void*) = nullptr; // null: cudaFree

    DeviceSlab() = default;
    DeviceSlab(const DeviceSlab&) = delete;
    DeviceSlab& operator=(const DeviceSlab&) = delete;
    ~DeviceSlab() {
        if (p && give_back) give_back(p);
        else if (p) (void)cudaFree(p);
    }
    bool alloc(size_t bytes, const SlabMemory& from, const std::vector<ds41::page_kinds::Span>& spans, const ds41::page_kinds::LayerBytes& outside, int rank) {
        if (from.alloc && from.release) {
            const ds41::page_kinds::Slab slab = from.alloc(bytes, spans, outside, from.keep_free_mib, rank);
            if (slab.lost || slab.full) return false;
            if (slab.p) {
                p         = slab.p;
                give_back = from.release;
                return true;
            }
        }
        return cudaMalloc(&p, bytes) == cudaSuccess && p != nullptr;
    }
    void* release() noexcept { void* q = p; p = nullptr; return q; }
};
#endif

inline void sha256_bytes(const uint8_t* data, size_t len, uint8_t out[32]) noexcept {
    ds41::sha256::Hasher h;
    h.update(data, len);
    h.finish(out);
}

struct ScopedFd {
    int fd = -1;
    explicit ScopedFd(int f = -1) noexcept : fd(f) {}
    ~ScopedFd() { reset(); }
    ScopedFd(const ScopedFd&) = delete;
    ScopedFd& operator=(const ScopedFd&) = delete;
    void reset(int f = -1) noexcept {
        if (fd >= 0) ::close(fd);
        fd = f;
    }
};

struct ScopedAlignedMem {
    void* ptr = nullptr;
    ScopedAlignedMem() = default;
    ~ScopedAlignedMem() { reset(); }
    ScopedAlignedMem(const ScopedAlignedMem&) = delete;
    ScopedAlignedMem& operator=(const ScopedAlignedMem&) = delete;
    bool alloc(size_t align, size_t bytes) noexcept {
        reset();
        if (bytes == 0u) return true;
        void* p = nullptr;
        if (::posix_memalign(&p, align, bytes) != 0 || !p) return false;
        ptr = p;
        return true;
    }
    void* release() noexcept {
        void* p = ptr;
        ptr = nullptr;
        return p;
    }
    void reset() noexcept {
        if (ptr) {
            std::free(ptr);
            ptr = nullptr;
        }
    }
};

inline bool checked_mul_u64(uint64_t a, uint64_t b, uint64_t& out) noexcept {
    if (a == 0u || b == 0u) {
        out = 0u;
        return true;
    }
    if (a > std::numeric_limits<uint64_t>::max() / b) return false;
    out = a * b;
    return true;
}

inline uint64_t dtype_elem_bytes(uint32_t dtype) noexcept {
    switch (dtype) {
        case DTYPE_F32:       return 4u;
        case DTYPE_BF16:      return 2u;
        case DTYPE_F8_E4M3:   return 1u;
        case DTYPE_F8_E8M0:   return 1u;
        case DTYPE_MXFP4_I8:  return 1u;
        case DTYPE_SCALE_HYB: return 1u;
        default:              return 0u;
    }
}

using Clock = std::chrono::steady_clock;

double elapsed(Clock::time_point t) {
    return std::chrono::duration<double>(Clock::now() - t).count();
}

// Only pread runs ahead on a single persistent worker thread. Wait before using its half,
// and join on every exit before the buffer or fd goes away.
struct PackWindows {
    int fd;
    uint64_t base;
    size_t bytes;
    uint8_t* buf;
    size_t width;
    bool ahead;
    PackLoadTimes* times;
    std::mutex mu;
    std::condition_variable cv;
    std::thread worker;
    size_t req_off = 0u;
    bool has_job = false;
    bool done = false;
    bool stop = false;
    bool in_flight = false;
    bool ok = false;
    bool serial = false;

    PackWindows(int f, uint64_t start, size_t n, void* p, size_t capacity, bool enable, PackLoadTimes* t)
        : fd(f), base(start), bytes(n), buf(static_cast<uint8_t*>(p)), width(capacity),
          ahead(enable && n > capacity), times(t) {
        if (ahead) width /= 2;
    }
    ~PackWindows() {
        if (worker.joinable()) {
            {
                std::lock_guard<std::mutex> lk(mu);
                stop = true;
            }
            cv.notify_one();
            worker.join();
        }
    }

    uint8_t* buffer(size_t off) const {
        return ahead && (off / width) % 2 ? buf + width : buf;
    }
    bool read(size_t off) const {
        const auto start = times ? Clock::now() : Clock::time_point{};
        const size_t n = std::min(width, bytes - off);
        for (size_t got = 0; got < n;) {
            const ssize_t r = ::pread(fd, buffer(off) + got, n - got, static_cast<off_t>(base + off + got));
            if (r < 0) {
                if (errno == EINTR) continue;
                return false;
            }
            if (r == 0) return false;
            got += static_cast<size_t>(r);
        }
        if (times) times->read += elapsed(start);
        return true;
    }
    void worker_loop() {
        std::unique_lock<std::mutex> lk(mu);
        for (;;) {
            cv.wait(lk, [this] { return stop || has_job; });
            if (stop && !has_job) break;
            const size_t off = req_off;
            has_job = false;
            lk.unlock();
            const bool res = read(off);
            lk.lock();
            ok = res;
            done = true;
            cv.notify_one();
        }
    }
    bool ensure_worker() {
        if (worker.joinable()) return true;
        try {
            worker = std::thread([this] { worker_loop(); });
            return true;
        } catch (...) {
            serial = true;
            if (times) ++times->fallback;
            return false;
        }
    }
    bool get(size_t off, bool needed = true, bool next_needed = true) {
        const auto start = times ? Clock::now() : Clock::time_point{};
        if (in_flight) {
            std::unique_lock<std::mutex> lk(mu);
            cv.wait(lk, [this] { return done; });
            const bool res = ok;
            in_flight = false;
            lk.unlock();
            if (!res) return false;
        } else if (needed && !read(off)) return false;
        if (times) times->wait += elapsed(start);
        if (ahead && !serial && next_needed && bytes - off > width) {
            if (ensure_worker()) {
                {
                    std::lock_guard<std::mutex> lk(mu);
                    req_off = off + width;
                    has_job = true;
                    done = false;
                    in_flight = true;
                }
                cv.notify_one();
                if (times) ++times->ahead;
            }
        }
        return true;
    }
};

// The caller can finish the queue even if the system has no more threads.
template<class Work>
void verify_window(size_t count, unsigned limit, bool ahead, Work work, std::atomic<bool>& failed) {
    if (limit == 1 || count < (ahead ? 8u : 16u)) return work();
    auto run = [&] {
        try { work(); } catch (...) { failed.store(true, std::memory_order_relaxed); }
    };
    const unsigned nt = std::min<size_t>(limit, count);
    std::thread pool[16];
    bool caller = ahead;
    try {
        for (unsigned i = ahead ? 1u : 0u; i < nt; ++i) pool[i] = std::thread(run);
    } catch (...) {
        caller = true;
    }
    if (caller) run();
    for (auto& th : pool) if (th.joinable()) th.join();
}

struct VerifyTime {
    PackLoadTimes* times;
    Clock::time_point start;
    explicit VerifyTime(PackLoadTimes* t) : times(t), start(t ? Clock::now() : Clock::time_point{}) {}
    ~VerifyTime() { if (times) times->verify += elapsed(start); }
};

// Strict bounds-checked decoder + SHA-256 verifier for DTYPE_SCALE_HYB matching pack/ds41_pack.py:152-160.
inline bool verify_scale_hybrid_sha256(
    const uint8_t* encoded,
    size_t encoded_nbytes,
    uint64_t rows,
    uint64_t cols,
    const uint8_t expected_sha256[32]
) {
    if (rows == 0u || cols == 0u) {
        if (encoded_nbytes != 0u) return false;
        uint8_t digest[32];
        sha256_bytes(nullptr, 0u, digest);
        return std::memcmp(digest, expected_sha256, 32) == 0;
    }
    if (!encoded) return false;
    if (cols > static_cast<uint64_t>(std::numeric_limits<size_t>::max() - 7u)) return false;
    const size_t cols_sz = static_cast<size_t>(cols);
    const size_t bit1_bytes = (cols_sz + 7u) / 8u;
    const size_t bit2_bytes = (cols_sz + 3u) / 4u;

    if (encoded_nbytes < 1u + bit1_bytes) return false; // the shortest row, so a damaged width cannot ask for any memory it likes

    std::vector<uint8_t> row_buf(cols_sz);
    ds41::sha256::Hasher sha;
    size_t off = 0u;
    for (uint64_t r = 0u; r < rows; ++r) {
        if (off >= encoded_nbytes) return false;
        const uint8_t mode = encoded[off++];
        if (mode == kScaleRow1Bit) {
            if (encoded_nbytes - off < 1u + bit1_bytes) return false;
            const uint8_t base = encoded[off++];
            const uint8_t* bits = encoded + off;
            off += bit1_bytes;
            for (size_t c = 0u; c < cols_sz; ++c) {
                const uint8_t bit = static_cast<uint8_t>((bits[c >> 3] >> (c & 7u)) & 1u);
                if (bit > static_cast<uint8_t>(255u - base)) return false;
                row_buf[c] = static_cast<uint8_t>(base + bit);
            }
        } else if (mode == kScaleRow2Bit) {
            if (encoded_nbytes - off < 1u + bit2_bytes) return false;
            const uint8_t base = encoded[off++];
            const uint8_t* bits = encoded + off;
            off += bit2_bytes;
            for (size_t c = 0u; c < cols_sz; ++c) {
                const uint8_t delta = static_cast<uint8_t>((bits[c >> 2] >> ((c & 3u) * 2u)) & 3u);
                if (delta > static_cast<uint8_t>(255u - base)) return false;
                row_buf[c] = static_cast<uint8_t>(base + delta);
            }
        } else if (mode == kScaleRowRaw) {
            if (encoded_nbytes - off < cols_sz) return false;
            std::memcpy(row_buf.data(), encoded + off, cols_sz);
            off += cols_sz;
        } else {
            return false;
        }
        sha.update(row_buf.data(), cols_sz);
    }
    if (off != encoded_nbytes) return false;

    uint8_t digest[32];
    sha.finish(digest);
    return std::memcmp(digest, expected_sha256, 32) == 0;
}

inline bool is_section_skipped(uint32_t section, uint32_t skip_mask) noexcept {
    return (section < 32u) && ((skip_mask & (1u << section)) != 0u);
}

// A pack may be a symlink, for example into a model cache; the target has to be a regular file.
inline bool open_pack_fd(const std::string& path, bool use_o_direct, ScopedFd& out_fd) noexcept {
    int base_flags = O_RDONLY;
#if defined(O_CLOEXEC)
    base_flags |= O_CLOEXEC;
#endif
    int flags = base_flags;
#if defined(__linux__) && defined(O_DIRECT)
    if (use_o_direct) flags |= O_DIRECT;
#else
    (void)use_o_direct;
#endif
    out_fd.reset(::open(path.c_str(), flags));
    if (out_fd.fd < 0 && flags != base_flags) {
        // Graceful fallback if filesystem does not support O_DIRECT (e.g., tmpfs/macOS).
        out_fd.reset(::open(path.c_str(), base_flags));
    }
    if (out_fd.fd < 0) return false;
    struct stat st{};
    if (::fstat(out_fd.fd, &st) != 0 || !S_ISREG(st.st_mode)) {
        out_fd.reset();
        return false;
    }
    return true;
}

// Track optional GB10 Display Carve-Out regions owned by a PackVmmLoader instance
// without altering PackVmmLoader's public ABI in include/ds41_vmm_loader.hpp.
std::mutex& carveout_slab_mutex() noexcept {
    static std::mutex mu;
    return mu;
}

std::unordered_map<const PackVmmLoader*, ds41::gb10_carveout::DisplayCarveoutRegion>& carveout_slab_map() {
    static std::unordered_map<const PackVmmLoader*, ds41::gb10_carveout::DisplayCarveoutRegion> reg;
    return reg;
}

bool release_carveout_for_loader(const PackVmmLoader* loader) noexcept {
    ds41::gb10_carveout::DisplayCarveoutRegion reg{};
    {
        std::lock_guard<std::mutex> lk(carveout_slab_mutex());
        auto it = carveout_slab_map().find(loader);
        if (it == carveout_slab_map().end()) return false;
        reg = it->second;
        carveout_slab_map().erase(it);
    }
    if (reg.valid()) {
        if (const auto* ops = ds41::gb10_carveout::get_runtime_ops(); ops && ops->free_slab) {
            ops->free_slab(reg);
        }
        return true;
    }
    return false;
}

} // namespace

PackVmmLoader::~PackVmmLoader() { drop_slab(); }

void PackVmmLoader::drop_slab() noexcept {
    if (!slab_) return;
    if (!release_carveout_for_loader(this)) {
        if (slab_release_) {
            slab_release_(slab_);
#if defined(DS41_CUDA_MALLOC_SLAB)
        } else if (slab_is_device_) {
            (void)cudaFree(slab_);
#endif
        } else {
            std::free(slab_);
        }
    }
    slab_           = nullptr;
    slab_is_device_ = false;
    slab_release_   = nullptr;
}

bool PackVmmLoader::load_file(const std::string& path, bool use_o_direct) {
    PackLoadOptions opts{};
    opts.use_o_direct = use_o_direct;
    opts.skip_section_mask = 0u;
    opts.verify_skipped_sha256 = true;
    return load_file(path, opts);
}

bool PackVmmLoader::load_file(const std::string& path, const PackLoadOptions& opts) {
    try {
        // Validate & stream into temporary locals first; only replace existing state on 100% success!
        ScopedFd fd;
        if (!open_pack_fd(path, opts.use_o_direct, fd)) return false;

        auto t0 = std::chrono::steady_clock::now();

        // Read 64 KiB aligned header block
        ScopedAlignedMem hdr_buf;
        if (!hdr_buf.alloc(kPackAlign, kPackAlign)) return false;
        ssize_t n = ::pread(fd.fd, hdr_buf.ptr, kPackAlign, 0);
        if (n < static_cast<ssize_t>(sizeof(PackHeader))) return false;

        PackHeader tmp_hdr{};
        std::memcpy(&tmp_hdr, hdr_buf.ptr, sizeof(PackHeader));
        hdr_buf.reset();

        // Atomic validation BEFORE mutating loader state (audit P0-12 / P1-13)
        if (std::memcmp(tmp_hdr.magic, kPackMagic, 8) != 0 || tmp_hdr.version != kPackVersion) {
            return false;
        }
        if (tmp_hdr.world_size == 0u || tmp_hdr.rank >= tmp_hdr.world_size) {
            return false;
        }
        if (tmp_hdr.data_offset == 0 ||
            (tmp_hdr.data_offset % kPackAlign) != 0 ||
            (tmp_hdr.total_file_bytes % kPackAlign) != 0 ||
            tmp_hdr.total_file_bytes < tmp_hdr.data_offset ||
            tmp_hdr.table_offset < sizeof(PackHeader) ||
            tmp_hdr.table_offset > tmp_hdr.data_offset ||
            tmp_hdr.num_tensors > (tmp_hdr.data_offset - tmp_hdr.table_offset) / sizeof(TensorEntry)) {
            return false;
        }
        struct stat st_file{};
        if (::fstat(fd.fd, &st_file) != 0 ||
            !S_ISREG(st_file.st_mode) ||
            st_file.st_size < 0 ||
            static_cast<uint64_t>(st_file.st_size) < tmp_hdr.total_file_bytes) {
            return false;
        }

        // Bound pre-verification metadata table allocation to block sparse-file OOM DoS
        constexpr uint64_t kMaxPackDataOffsetBytes = 256ULL << 20;
        if (tmp_hdr.data_offset > kMaxPackDataOffsetBytes ||
            tmp_hdr.data_offset > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
            return false;
        }
        ScopedAlignedMem tbl_buf;
        if (!tbl_buf.alloc(kPackAlign, static_cast<size_t>(tmp_hdr.data_offset))) {
            return false;
        }
        size_t got = 0;
        while (got < static_cast<size_t>(tmp_hdr.data_offset)) {
            ssize_t r = ::pread(fd.fd, static_cast<uint8_t*>(tbl_buf.ptr) + got,
                                static_cast<size_t>(tmp_hdr.data_offset) - got, static_cast<off_t>(got));
            if (r <= 0) return false;
            got += static_cast<size_t>(r);
        }
        std::vector<TensorEntry> tmp_entries(static_cast<size_t>(tmp_hdr.num_tensors));
        if (tmp_hdr.num_tensors > 0) {
            std::memcpy(tmp_entries.data(), static_cast<uint8_t*>(tbl_buf.ptr) + tmp_hdr.table_offset,
                        static_cast<size_t>(tmp_hdr.num_tensors) * sizeof(TensorEntry));
        }
        tbl_buf.reset();

        std::unordered_map<std::string, size_t> tmp_map;
        tmp_map.reserve(tmp_entries.size());
        for (size_t i = 0; i < tmp_entries.size(); ++i) {
            const auto& e = tmp_entries[i];
            if (e.data_offset < tmp_hdr.data_offset ||
                e.data_offset > tmp_hdr.total_file_bytes ||
                e.data_nbytes > (tmp_hdr.total_file_bytes - e.data_offset)) {
                return false;
            }
            const uint64_t elem_b = dtype_elem_bytes(e.dtype);
            if (elem_b == 0u || e.ndim > 4u) {
                return false;
            }
            if (e.dtype == DTYPE_SCALE_HYB) {
                if (e.ndim != 2u) return false;
                uint64_t logical_expected = 0u;
                if (!checked_mul_u64(e.shape[0], e.shape[1], logical_expected) ||
                    logical_expected != e.logical_nbytes) {
                    return false;
                }
            } else {
                // Raw tensors MUST match stored length == logical length and dtype/shape byte count!
                if (e.data_nbytes != e.logical_nbytes) {
                    return false;
                }
                if (e.ndim > 0u) {
                    uint64_t elems = 1u;
                    for (uint32_t d = 0u; d < e.ndim; ++d) {
                        if (!checked_mul_u64(elems, e.shape[d], elems)) return false;
                    }
                    uint64_t expected_bytes = 0u;
                    if (!checked_mul_u64(elems, elem_b, expected_bytes) ||
                        expected_bytes != e.logical_nbytes) {
                        return false;
                    }
                }
            }
            std::string nm(e.name, strnlen(e.name, sizeof(e.name)));
            if (!tmp_map.emplace(std::move(nm), i).second) {
                return false; // duplicate tensor name rejected
            }
        }

        // Stream 64 KiB aligned payload slab [data_offset .. total_file_bytes) via O_DIRECT bursts!
        const uint64_t payload_u64 = tmp_hdr.total_file_bytes - tmp_hdr.data_offset;
        if (payload_u64 > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) return false;
        const size_t tmp_payload = static_cast<size_t>(payload_u64);
        const char* skip_sha_env = std::getenv("DS41_SKIP_BOOT_SHA256");
        const bool skip_sha = (skip_sha_env && std::strcmp(skip_sha_env, "1") == 0);

        PackLoadTimes* const times = opts.times;
        if (times) *times = {};
        const bool ahead = opts.read_ahead && !skip_sha && opts.verify_skipped_sha256;
        uint8_t* committed_slab = nullptr;
        bool committed_is_device = false;
        void (*committed_release)(void*) = nullptr;
        size_t committed_payload_bytes = tmp_payload;
        std::vector<size_t> tmp_slab_offsets;
        uint64_t tmp_skipped_bytes = 0u;
        uint64_t tmp_skipped_verified = 0u;
        uint64_t tmp_external_bytes = 0u;
        uint64_t tmp_cut_bytes = 0u;

        // Auto-enable Vision NVMe offload on NVMe-offload worlds (W <= 2) split packs
        // (unless explicitly disabled via DS41_TP2_VISION_OFFLOAD=0). Reclaims ~926 MiB ViT
        // weights (+ ~211 MiB workspace) while keeping Vision 100% ON via SHA-256-verified
        // on-demand reload + 60s idle unload. W=3/W=4 packs stay 100% untouched.
        uint32_t effective_skip_mask = opts.skip_section_mask;
        if (tmp_hdr.world_size == 1u || tmp_hdr.world_size == 2u) {
            bool has_vision_vit     = false;
            bool has_routed_experts = false;
            for (const auto& e : tmp_entries) {
                if (e.section == static_cast<uint32_t>(SEC_VISION_VIT)) has_vision_vit = true;
                if (is_main_layer_routed_expert(e))                     has_routed_experts = true;
            }
            const bool is_split_pack =
                (!has_routed_experts) ||
                ((opts.skip_section_mask & (1u << static_cast<uint32_t>(SEC_MOE_EXPERTS))) != 0u);
            const bool budget_requests_offload = has_vision_vit && is_split_pack;
            if (ds41::vision_offload::env_tp2_vision_offload_enabled(
                    static_cast<int>(tmp_hdr.world_size), budget_requests_offload)) {
                effective_skip_mask |= (1u << static_cast<uint32_t>(SEC_VISION_VIT));
            }
        }

        // Tensors that the caller's sink takes instead of the slab.
        std::vector<uint8_t> external(tmp_entries.size(), 0u);
        bool any_external = false;
        for (size_t i = 0; opts.external_sink && i < tmp_entries.size(); ++i) {
            if (is_section_skipped(tmp_entries[i].section, effective_skip_mask) ||
                !opts.external_sink->wants(tmp_entries[i])) {
                continue;
            }
            external[i] = 1u;
            any_external = true;
            tmp_external_bytes += tmp_entries[i].data_nbytes;
        }

        // Before a cut changes the shapes, by which the digest tells whole tensors.
        const uint64_t tmp_digest = ds41::pack::replicated_weights_digest(tmp_entries.data(), tmp_entries.size());

        // Tensors of which this rank keeps only one block.
        std::vector<TensorBlock> blocks;
        for (size_t i = 0; opts.block_of && i < tmp_entries.size(); ++i) {
            const auto& e = tmp_entries[i];
            if (external[i] != 0u || is_section_skipped(e.section, effective_skip_mask)) continue;
            const TensorBlock b = opts.block_of(e, static_cast<int>(tmp_hdr.rank), static_cast<int>(tmp_hdr.world_size));
            if (!b.set()) continue;
            const uint64_t cols = e.ndim == 2u ? e.shape[1] : 1u;
            if (e.dtype == DTYPE_SCALE_HYB || e.ndim < 1u || e.ndim > 2u || b.cols == 0u ||
                b.row > e.shape[0] || b.rows > e.shape[0] - b.row || b.col > cols || b.cols > cols - b.col) {
                return false;
            }
            if (blocks.empty()) blocks.resize(tmp_entries.size());
            blocks[i] = b;
            blocks[i].of_rows = e.shape[0];
            blocks[i].of_cols = cols;
        }

        // ====================================================================
        // Path A (nothing skipped): whole slab
        // ====================================================================
        if (effective_skip_mask == 0u && !any_external && blocks.empty()) {
#if defined(DS41_CUDA_MALLOC_SLAB)
            // On Blackwell GB10, cudaMalloc achieves 250 GB/s cold DRAM & 1536 GB/s L2-hot vs
            // posix_memalign HMM's 158 GB/s cold & 295 GB/s L2-hot (5.2x L2 penalty!).
            // Stream via a 64 MiB O_DIRECT-aligned bounce buffer into cudaMalloc while verifying
            // per-tensor SHA-256 in parallel across 16 CPU cores!
            const char* force_host_env = std::getenv("DS41_FORCE_HOST_SLAB");
            const bool use_cuda_slab = !(force_host_env && std::strcmp(force_host_env, "1") == 0) && (tmp_payload > 0);
            if (use_cuda_slab) {
                std::vector<ds41::page_kinds::Span> spans;
                if (opts.slab_memory.alloc) for (const auto& e : tmp_entries) {
                    spans.push_back({static_cast<size_t>(e.data_offset - tmp_hdr.data_offset), static_cast<size_t>(e.data_nbytes),
                                     read_in_layer(e, opts.slab_memory.experts)});
                }
                DeviceSlab dev_guard;
                if (!dev_guard.alloc(tmp_payload, opts.slab_memory, spans, {}, static_cast<int>(tmp_hdr.rank))) return false;
                void* const dev_ptr = dev_guard.p;

                const size_t kBounce = 64ULL * 1024 * 1024; // 64 MiB multiple of 64 KiB
                ScopedAlignedMem bounce;
                if (!bounce.alloc(kPackAlign, std::min(kBounce, tmp_payload))) return false;
                PackWindows windows(fd.fd, tmp_hdr.data_offset, tmp_payload, bounce.ptr, kBounce, ahead, times);

                // Build offset-sorted index for streaming SHA-256 across bounce windows
                std::vector<size_t> order;
                if (!skip_sha && !tmp_entries.empty()) {
                    order.resize(tmp_entries.size());
                    for (size_t i = 0; i < order.size(); ++i) order[i] = i;
                    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
                        return tmp_entries[a].data_offset < tmp_entries[b].data_offset;
                    });
                }
                struct PartialTensor {
                    size_t idx = 0;
                    uint64_t end_rel = 0;
                    bool is_hyb = false;
                    ds41::sha256::Hasher sha;
                    std::vector<uint8_t> hyb_buf;
                };
                std::vector<PartialTensor> partials;
                size_t ord_cursor = 0;
                unsigned hw = std::thread::hardware_concurrency();
                unsigned n_threads = (hw > 1u) ? std::min<unsigned>(hw, 16u) : 1u;

                if (times) times->setup = elapsed(t0);
                size_t off = 0;
                while (off < tmp_payload) {
                    size_t to_read = std::min(windows.width, tmp_payload - off);
                    if (!windows.get(off)) return false;
                    auto* bptr = windows.buffer(off);
                    ds41::pretouch_host_pages(bptr, to_read);
                    if (cudaMemcpy(static_cast<uint8_t*>(dev_ptr) + off, bptr, to_read, cudaMemcpyHostToDevice) != cudaSuccess) {
                        return false;
                    }
                    if (!skip_sha) {
                        VerifyTime timer(times);
                        const uint64_t win_lo = static_cast<uint64_t>(off);
                        const uint64_t win_hi = win_lo + static_cast<uint64_t>(to_read);

                        // 1) Continue any spanning tensors from previous window
                        std::vector<PartialTensor> next_partials;
                        for (auto& pt : partials) {
                            const auto& e = tmp_entries[pt.idx];
                            const uint64_t t_end = pt.end_rel;
                            const uint64_t take_hi = std::min(t_end, win_hi);
                            const size_t nbytes = static_cast<size_t>(take_hi - win_lo);
                            if (pt.is_hyb) {
                                pt.hyb_buf.insert(pt.hyb_buf.end(), bptr, bptr + nbytes);
                            } else {
                                pt.sha.update(bptr, nbytes);
                            }
                            if (t_end <= win_hi) {
                                if (pt.is_hyb) {
                                    if (!verify_scale_hybrid_sha256(pt.hyb_buf.data(), pt.hyb_buf.size(),
                                                                    e.shape[0], e.shape[1], e.sha256)) {
                                        return false;
                                    }
                                } else {
                                    uint8_t digest[32];
                                    pt.sha.finish(digest);
                                    if (std::memcmp(digest, e.sha256, 32) != 0) return false;
                                }
                            } else {
                                next_partials.push_back(std::move(pt));
                            }
                        }
                        partials = std::move(next_partials);

                        // 2) Collect tensors starting inside [win_lo, win_hi)
                        std::vector<size_t> complete_in_win;
                        while (ord_cursor < order.size()) {
                            const size_t idx = order[ord_cursor];
                            const auto& e = tmp_entries[idx];
                            const uint64_t rel_off = e.data_offset - tmp_hdr.data_offset;
                            if (rel_off >= win_hi) break;
                            const uint64_t rel_end = rel_off + e.data_nbytes;
                            if (rel_end <= win_hi) {
                                complete_in_win.push_back(idx);
                            } else {
                                PartialTensor pt;
                                pt.idx = idx;
                                pt.end_rel = rel_end;
                                pt.is_hyb = (e.dtype == DTYPE_SCALE_HYB);
                                const size_t first_n = static_cast<size_t>(win_hi - rel_off);
                                const uint8_t* src = bptr + static_cast<size_t>(rel_off - win_lo);
                                if (pt.is_hyb) {
                                    pt.hyb_buf.reserve(static_cast<size_t>(e.data_nbytes));
                                    pt.hyb_buf.insert(pt.hyb_buf.end(), src, src + first_n);
                                } else {
                                    pt.sha.update(src, first_n);
                                }
                                partials.push_back(std::move(pt));
                            }
                            ++ord_cursor;
                        }

                        // 3) Verify all complete tensors in this window in parallel across 16 cores!
                        if (!complete_in_win.empty()) {
                            std::atomic<size_t> next_k{0};
                            std::atomic<bool> failed{false};
                            auto worker = [&]() {
                                while (!failed.load(std::memory_order_relaxed)) {
                                    size_t k = next_k.fetch_add(1, std::memory_order_relaxed);
                                    if (k >= complete_in_win.size()) break;
                                    const auto& e = tmp_entries[complete_in_win[k]];
                                    const uint64_t rel_off = e.data_offset - tmp_hdr.data_offset;
                                    const uint8_t* data_ptr = (e.data_nbytes > 0)
                                        ? (bptr + static_cast<size_t>(rel_off - win_lo))
                                        : nullptr;
                                    if (e.dtype == DTYPE_SCALE_HYB) {
                                        if (!verify_scale_hybrid_sha256(data_ptr, static_cast<size_t>(e.data_nbytes),
                                                                        e.shape[0], e.shape[1], e.sha256)) {
                                            failed.store(true, std::memory_order_relaxed);
                                            break;
                                        }
                                    } else {
                                        uint8_t digest[32];
                                        sha256_bytes(data_ptr, static_cast<size_t>(e.data_nbytes), digest);
                                        if (std::memcmp(digest, e.sha256, 32) != 0) {
                                            failed.store(true, std::memory_order_relaxed);
                                            break;
                                        }
                                    }
                                }
                            };
                            verify_window(complete_in_win.size(), n_threads, windows.ahead, worker, failed);
                            if (failed.load(std::memory_order_relaxed)) return false;
                        }
                    }
                    off += to_read;
                }
                // Handle any zero-byte trailing tensors at EOF
                if (!skip_sha) {
                    if (!partials.empty()) return false;
                    while (ord_cursor < order.size()) {
                        const auto& e = tmp_entries[order[ord_cursor++]];
                        if (e.data_nbytes != 0u) return false;
                        uint8_t digest[32];
                        sha256_bytes(nullptr, 0u, digest);
                        if (std::memcmp(digest, e.sha256, 32) != 0) return false;
                    }
                }
#if defined(__linux__) && defined(POSIX_FADV_DONTNEED)
                (void)::posix_fadvise(fd.fd, 0, 0, POSIX_FADV_DONTNEED);
#endif
                fd.reset();
                committed_release = dev_guard.give_back;
                committed_slab = static_cast<uint8_t*>(dev_guard.release());
                committed_is_device = true;
            } else
#endif
            {
                ScopedAlignedMem tmp_slab;
                if (tmp_payload > 0) {
                    if (!tmp_slab.alloc(kPackAlign, tmp_payload)) return false;
                    auto* slab_bytes = static_cast<uint8_t*>(tmp_slab.ptr);

                    const size_t kChunk = 16ULL * 1024 * 1024; // 16 MiB multiple of 64 KiB
                    size_t off = 0;
                    while (off < tmp_payload) {
                        size_t to_read = std::min(kChunk, tmp_payload - off);
                        ssize_t r = ::pread(fd.fd, slab_bytes + off, to_read, static_cast<off_t>(tmp_hdr.data_offset + off));
                        if (r <= 0) return false;
                        off += static_cast<size_t>(r);
                    }
                }
#if defined(__linux__) && defined(POSIX_FADV_DONTNEED)
                (void)::posix_fadvise(fd.fd, 0, 0, POSIX_FADV_DONTNEED);
#endif
                fd.reset();

                // Verify stored per-tensor SHA-256 for EVERY tensor (both raw AND DTYPE_SCALE_HYB) before committing!
                const auto* slab_base = static_cast<const uint8_t*>(tmp_slab.ptr);
                if (!skip_sha && !tmp_entries.empty()) {
                    unsigned hw = std::thread::hardware_concurrency();
                    unsigned n_threads = (hw > 1u) ? std::min<unsigned>(hw, 16u) : 1u;
                    if (tmp_entries.size() < 64u) n_threads = 1u;
                    std::atomic<size_t> next_idx{0};
                    std::atomic<bool> failed{false};
                    auto worker = [&]() {
                        while (!failed.load(std::memory_order_relaxed)) {
                            size_t i = next_idx.fetch_add(1, std::memory_order_relaxed);
                            if (i >= tmp_entries.size()) break;
                            const auto& e = tmp_entries[i];
                            const uint8_t* data_ptr = (e.data_nbytes > 0)
                                ? (slab_base + static_cast<size_t>(e.data_offset - tmp_hdr.data_offset))
                                : nullptr;
                            if (e.dtype == DTYPE_SCALE_HYB) {
                                if (!verify_scale_hybrid_sha256(
                                        data_ptr, static_cast<size_t>(e.data_nbytes),
                                        e.shape[0], e.shape[1], e.sha256)) {
                                    failed.store(true, std::memory_order_relaxed);
                                    break;
                                }
                            } else {
                                uint8_t digest[32];
                                sha256_bytes(data_ptr, static_cast<size_t>(e.data_nbytes), digest);
                                if (std::memcmp(digest, e.sha256, 32) != 0) {
                                    failed.store(true, std::memory_order_relaxed);
                                    break;
                                }
                            }
                        }
                    };
                    if (n_threads <= 1u) {
                        worker();
                    } else {
                        std::vector<std::thread> threads;
                        threads.reserve(n_threads);
                        for (unsigned t = 0; t < n_threads; ++t) threads.emplace_back(worker);
                        for (auto& th : threads) th.join();
                    }
                    if (failed.load(std::memory_order_relaxed)) {
                        return false;
                    }
                }
                committed_slab = static_cast<uint8_t*>(tmp_slab.release());
                committed_is_device = false;
            }
        } else {
            // ================================================================
            // Path B (a section or an external tensor is skipped, or a tensor is cut): Split-Section Streaming
            //   - Loads ONLY non-skipped tensors into compact 64 KiB-aligned slab_
            //   - Streams skipped sections (e.g. SEC_MOE_EXPERTS) through bounded
            //     O_DIRECT bounce buffer to verify SHA-256 at boot (fail-closed!)
            //   - Streams external tensors to their sink and verifies them like loaded ones
            // ================================================================
            const auto is_skipped = [&](size_t idx) noexcept {
                return external[idx] != 0u || is_section_skipped(tmp_entries[idx].section, effective_skip_mask);
            };
            const auto must_verify = [&](size_t idx) noexcept {
                return !skip_sha && (!is_skipped(idx) || external[idx] != 0u || opts.verify_skipped_sha256);
            };
            tmp_slab_offsets.assign(tmp_entries.size(), std::numeric_limits<size_t>::max());
            std::vector<size_t> order(tmp_entries.size());
            for (size_t i = 0; i < order.size(); ++i) order[i] = i;
            std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
                if (tmp_entries[a].data_offset != tmp_entries[b].data_offset) {
                    return tmp_entries[a].data_offset < tmp_entries[b].data_offset;
                }
                return a < b;
            });

            const auto padded_bytes = [](uint64_t n) noexcept { return n + (kPackAlign - n % kPackAlign) % kPackAlign; };
            const auto block_bytes = [&](size_t idx) noexcept {
                return blocks[idx].rows * blocks[idx].cols * dtype_elem_bytes(tmp_entries[idx].dtype);
            };
            size_t cur_slab_off = 0u;
            std::vector<ds41::page_kinds::Span> spans;
            ds41::page_kinds::LayerBytes        outside{};
            const auto place_in_slab = [&](size_t idx, uint64_t bytes) {
                tmp_slab_offsets[idx] = cur_slab_off;
                if (opts.slab_memory.alloc) {
                    spans.push_back({cur_slab_off, static_cast<size_t>(bytes), read_in_layer(tmp_entries[idx], opts.slab_memory.experts)});
                }
                cur_slab_off += static_cast<size_t>(bytes);
            };
            for (size_t idx : order) {
                const auto& e = tmp_entries[idx];
                if (is_skipped(idx)) {
                    tmp_skipped_bytes += e.data_nbytes;
                    if (const int l = read_in_layer(e, false); opts.slab_memory.alloc && external[idx] != 0u && l != ds41::page_kinds::kCold) {
                        const TensorBlock b = opts.block_of ? opts.block_of(e, static_cast<int>(tmp_hdr.rank), static_cast<int>(tmp_hdr.world_size)) : TensorBlock{};
                        outside[static_cast<size_t>(l)] += static_cast<size_t>(b.set() ? b.rows * b.cols * dtype_elem_bytes(e.dtype) : e.data_nbytes);
                    }
                    continue;
                }
                if (!blocks.empty() && blocks[idx].set()) {
                    const uint64_t kept = padded_bytes(block_bytes(idx));
                    place_in_slab(idx, kept);
                    tmp_cut_bytes += padded_bytes(e.data_nbytes) - kept;
                    continue;
                }
                if (e.data_nbytes == 0u) {
                    tmp_slab_offsets[idx] = cur_slab_off;
                    continue;
                }
                const uint64_t rem = e.data_nbytes % kPackAlign;
                const uint64_t padded = e.data_nbytes + (rem ? (kPackAlign - rem) : 0ULL);
                if (padded > static_cast<uint64_t>(std::numeric_limits<size_t>::max() - cur_slab_off)) {
                    return false;
                }
                place_in_slab(idx, padded);
            }
            committed_payload_bytes = cur_slab_off;

            bool use_cuda_slab = false;
            ScopedAlignedMem host_slab;
#if defined(DS41_CUDA_MALLOC_SLAB)
            DeviceSlab dev_guard;
#endif

            if (cur_slab_off > 0u) {
#if defined(DS41_CUDA_MALLOC_SLAB)
                const char* force_host_env = std::getenv("DS41_FORCE_HOST_SLAB");
                use_cuda_slab = !(force_host_env && std::strcmp(force_host_env, "1") == 0);
                if (use_cuda_slab) {
                    if (!dev_guard.alloc(cur_slab_off, opts.slab_memory, spans, outside, static_cast<int>(tmp_hdr.rank))) return false;
                } else
#endif
                {
                    if (!host_slab.alloc(kPackAlign, cur_slab_off)) return false;
                }
            }

            uint8_t* slab_dst_base =
#if defined(DS41_CUDA_MALLOC_SLAB)
                use_cuda_slab ? static_cast<uint8_t*>(dev_guard.p) :
#endif
                static_cast<uint8_t*>(host_slab.ptr);

            auto copy_to_slab = [&](size_t dst_off, const uint8_t* src, size_t nbytes) -> bool {
                if (nbytes == 0u) return true;
#if defined(DS41_CUDA_MALLOC_SLAB)
                if (use_cuda_slab) {
                    return cudaMemcpy(slab_dst_base + dst_off, src, nbytes, cudaMemcpyHostToDevice) == cudaSuccess;
                }
#endif
                std::memcpy(slab_dst_base + dst_off, src, nbytes);
                return true;
            };

            const size_t kBounce = 16ULL * 1024 * 1024; // 16 MiB multiple of 64 KiB
            ScopedAlignedMem bounce;
            if (tmp_payload > 0u) {
                if (!bounce.alloc(kPackAlign, std::min(kBounce, tmp_payload))) return false;
            }
            PackWindows windows(fd.fd, tmp_hdr.data_offset, tmp_payload, bounce.ptr, kBounce, ahead, times);
            ScopedAlignedMem cut_buf;
            if (!blocks.empty() && !cut_buf.alloc(kPackAlign, std::min(kBounce, tmp_payload))) return false;

            // Bytes [at, at + n) of a loaded tensor, n <= kBounce, go to their place in the slab.
            auto place = [&](size_t idx, uint64_t at, const uint8_t* src, size_t n) -> bool {
                if (blocks.empty() || !blocks[idx].set()) return copy_to_slab(tmp_slab_offsets[idx] + static_cast<size_t>(at), src, n);
                const auto& e = tmp_entries[idx];
                auto* packed = static_cast<uint8_t*>(cut_buf.ptr);
                const auto r = copy_block_part(blocks[idx], e.ndim == 2u ? e.shape[1] : 1u, dtype_elem_bytes(e.dtype), at, src, n, packed);
                return copy_to_slab(tmp_slab_offsets[idx] + static_cast<size_t>(r.off), packed, static_cast<size_t>(r.n));
            };

            struct PartialTensor {
                size_t idx = 0;
                uint64_t rel_off = 0;
                uint64_t end_rel = 0;
                bool skipped = false;
                bool verify = false;
                bool is_hyb = false;
                ds41::sha256::Hasher sha;
                std::vector<uint8_t> hyb_buf;
            };
            std::vector<PartialTensor> partials;
            size_t ord_cursor = 0u;
            unsigned hw = std::thread::hardware_concurrency();
            unsigned n_threads = (hw > 1u) ? std::min<unsigned>(hw, 16u) : 1u;

            if (times) times->setup = elapsed(t0);
            size_t off = 0u;
            while (off < tmp_payload) {
                const size_t to_read = std::min(windows.width, tmp_payload - off);
                const uint64_t win_lo = static_cast<uint64_t>(off);
                const uint64_t win_hi = win_lo + static_cast<uint64_t>(to_read);

                auto needed = [&](uint64_t lo, uint64_t hi) {
                    for (const auto& pt : partials) {
                        if (pt.end_rel > lo && (!pt.skipped || pt.verify || external[pt.idx])) return true;
                    }
                    for (size_t j = ord_cursor; j < order.size(); ++j) {
                        const size_t idx = order[j];
                        const auto& e = tmp_entries[idx];
                        const uint64_t at = e.data_offset - tmp_hdr.data_offset;
                        if (at >= hi) break;
                        if (at < lo && at + e.data_nbytes <= lo) continue;
                        if (!is_skipped(idx) || must_verify(idx) || external[idx]) return true;
                    }
                    return false;
                };
                const bool need_cur = needed(win_lo, win_hi);
                const bool next = windows.ahead && win_hi < tmp_payload &&
                    needed(win_hi, win_hi + std::min<uint64_t>(windows.width, tmp_payload - win_hi));
                if (!windows.get(off, need_cur, next)) return false;
                auto* bptr = windows.buffer(off);
#if defined(DS41_CUDA_MALLOC_SLAB)
                if (use_cuda_slab && need_cur) ds41::pretouch_host_pages(bptr, to_read);
#endif

                // 1) Continue spanning tensors from previous windows
                std::vector<PartialTensor> next_partials;
                for (auto& pt : partials) {
                    const auto& e = tmp_entries[pt.idx];
                    const uint64_t take_hi = std::min(pt.end_rel, win_hi);
                    const size_t nbytes = static_cast<size_t>(take_hi - win_lo);
                    if (!pt.skipped) {
                        if (!place(pt.idx, win_lo - pt.rel_off, bptr, nbytes)) return false;
                    } else if (external[pt.idx] != 0u &&
                               !opts.external_sink->absorb(e, win_lo - pt.rel_off, bptr, nbytes)) {
                        return false;
                    }
                    VerifyTime timer(pt.verify ? times : nullptr);
                    if (pt.verify) {
                        if (pt.is_hyb) {
                            pt.hyb_buf.insert(pt.hyb_buf.end(), bptr, bptr + nbytes);
                        } else {
                            pt.sha.update(bptr, nbytes);
                        }
                    }
                    if (pt.end_rel <= win_hi) {
                        if (pt.verify) {
                            if (pt.is_hyb) {
                                if (!verify_scale_hybrid_sha256(pt.hyb_buf.data(), pt.hyb_buf.size(),
                                                                e.shape[0], e.shape[1], e.sha256)) {
                                    return false;
                                }
                            } else {
                                uint8_t digest[32];
                                pt.sha.finish(digest);
                                if (std::memcmp(digest, e.sha256, 32) != 0) return false;
                            }
                            if (pt.skipped) ++tmp_skipped_verified;
                        }
                    } else {
                        next_partials.push_back(std::move(pt));
                    }
                }
                partials = std::move(next_partials);

                // 2) Process tensors starting inside [win_lo, win_hi)
                std::vector<size_t> complete_to_verify;
                while (ord_cursor < order.size()) {
                    const size_t idx = order[ord_cursor];
                    const auto& e = tmp_entries[idx];
                    const uint64_t rel_off = e.data_offset - tmp_hdr.data_offset;
                    if (rel_off >= win_hi) break;
                    const uint64_t rel_end = rel_off + e.data_nbytes;
                    const bool sk = is_skipped(idx);
                    const bool vf = must_verify(idx);
                    if (external[idx] != 0u && e.data_nbytes > 0u &&
                        !opts.external_sink->absorb(e, 0u, bptr + static_cast<size_t>(rel_off - win_lo),
                                                    static_cast<size_t>(std::min(rel_end, win_hi) - rel_off))) {
                        return false;
                    }

                    if (rel_end <= win_hi) {
                        if (!sk && e.data_nbytes > 0u) {
                            const uint8_t* src = bptr + static_cast<size_t>(rel_off - win_lo);
                            if (!place(idx, 0u, src, static_cast<size_t>(e.data_nbytes))) {
                                return false;
                            }
                        }
                        if (vf) {
                            complete_to_verify.push_back(idx);
                            if (sk) ++tmp_skipped_verified;
                        }
                    } else {
                        const size_t first_n = static_cast<size_t>(win_hi - rel_off);
                        const uint8_t* src = bptr + static_cast<size_t>(rel_off - win_lo);
                        if (!sk) {
                            if (!place(idx, 0u, src, first_n)) return false;
                        }
                        PartialTensor pt;
                        pt.idx = idx;
                        pt.rel_off = rel_off;
                        pt.end_rel = rel_end;
                        pt.skipped = sk;
                        pt.verify = vf;
                        pt.is_hyb = (e.dtype == DTYPE_SCALE_HYB);
                        if (vf) {
                            VerifyTime timer(times);
                            if (pt.is_hyb) {
                                pt.hyb_buf.reserve(static_cast<size_t>(e.data_nbytes));
                                pt.hyb_buf.insert(pt.hyb_buf.end(), src, src + first_n);
                            } else {
                                pt.sha.update(src, first_n);
                            }
                        }
                        partials.push_back(std::move(pt));
                    }
                    ++ord_cursor;
                }

                // 3) Verify complete tensors (both loaded and skipped) in parallel across CPU cores!
                if (!complete_to_verify.empty()) {
                    VerifyTime timer(times);
                    std::atomic<size_t> next_k{0};
                    std::atomic<bool> failed{false};
                    auto worker = [&]() {
                        while (!failed.load(std::memory_order_relaxed)) {
                            size_t k = next_k.fetch_add(1, std::memory_order_relaxed);
                            if (k >= complete_to_verify.size()) break;
                            const auto& e = tmp_entries[complete_to_verify[k]];
                            const uint64_t rel_off = e.data_offset - tmp_hdr.data_offset;
                            const uint8_t* data_ptr = (e.data_nbytes > 0u)
                                ? (bptr + static_cast<size_t>(rel_off - win_lo))
                                : nullptr;
                            if (e.dtype == DTYPE_SCALE_HYB) {
                                if (!verify_scale_hybrid_sha256(data_ptr, static_cast<size_t>(e.data_nbytes),
                                                                e.shape[0], e.shape[1], e.sha256)) {
                                    failed.store(true, std::memory_order_relaxed);
                                    break;
                                }
                            } else {
                                uint8_t digest[32];
                                sha256_bytes(data_ptr, static_cast<size_t>(e.data_nbytes), digest);
                                if (std::memcmp(digest, e.sha256, 32) != 0) {
                                    failed.store(true, std::memory_order_relaxed);
                                    break;
                                }
                            }
                        }
                    };
                    verify_window(complete_to_verify.size(), n_threads, windows.ahead, worker, failed);
                    if (failed.load(std::memory_order_relaxed)) return false;
                }

                off += to_read;
            }

            if (!partials.empty()) return false;
            while (ord_cursor < order.size()) {
                const size_t idx = order[ord_cursor++];
                const auto& e = tmp_entries[idx];
                if (e.data_nbytes != 0u) return false;
                if (must_verify(idx)) {
                    uint8_t digest[32];
                    sha256_bytes(nullptr, 0u, digest);
                    if (std::memcmp(digest, e.sha256, 32) != 0) return false;
                    if (is_skipped(idx)) ++tmp_skipped_verified;
                }
            }

            // Everything is verified. From here on a cut tensor has the shape of its block.
            for (size_t i = 0; i < blocks.size(); ++i) {
                if (!blocks[i].set()) continue;
                auto& e = tmp_entries[i];
                e.data_nbytes = e.logical_nbytes = block_bytes(i);
                e.shape[0] = blocks[i].rows;
                if (e.ndim == 2u) e.shape[1] = blocks[i].cols;
            }

#if defined(__linux__) && defined(POSIX_FADV_DONTNEED)
            (void)::posix_fadvise(fd.fd, 0, 0, POSIX_FADV_DONTNEED);
#endif
            fd.reset();
#if defined(DS41_CUDA_MALLOC_SLAB)
            committed_release = dev_guard.give_back;
            committed_slab = use_cuda_slab
                ? static_cast<uint8_t*>(dev_guard.release())
                : static_cast<uint8_t*>(host_slab.release());
            committed_is_device = use_cuda_slab;
#else
            (void)use_cuda_slab;
            committed_slab = static_cast<uint8_t*>(host_slab.release());
            committed_is_device = false;
#endif
        }

        // Commit validated state atomically!
        drop_slab();
        hdr_ = tmp_hdr;
        entries_ = std::move(tmp_entries);
        blocks_ = std::move(blocks);
        slab_offsets_ = std::move(tmp_slab_offsets);
        name_map_ = std::move(tmp_map);
        slab_ = committed_slab;
        slab_is_device_ = committed_is_device;
        slab_release_ = committed_release;
        payload_bytes_ = committed_payload_bytes;
        skip_section_mask_ = effective_skip_mask;
        skipped_payload_bytes_ = tmp_skipped_bytes;
        external_payload_bytes_ = tmp_external_bytes;
        cut_payload_bytes_ = tmp_cut_bytes;
        replicated_weights_digest_ = tmp_digest;
        skipped_verified_tensors_ = tmp_skipped_verified;
        loaded_path_ = path;

        auto t1 = std::chrono::steady_clock::now();
        double sec = std::chrono::duration<double>(t1 - t0).count();
        last_gb_s_ = (sec > 0.0) ? (double(hdr_.total_file_bytes) / (sec * 1e9)) : 0.0;
        return true;
    } catch (...) {
        return false;
    }
}

const TensorEntry* PackVmmLoader::find(const std::string& name) const {
    auto it = name_map_.find(name);
    if (it == name_map_.end()) return nullptr;
    return &entries_[it->second];
}

bool PackVmmLoader::is_tensor_skipped(const TensorEntry* e) const {
    if (!e) return false;
    if (is_section_skipped(e->section, skip_section_mask_)) return true;
    return external_payload_bytes_ != 0u && !tensor_data(e);
}

const TensorBlock* PackVmmLoader::block_of(const TensorEntry* e) const {
    if (blocks_.empty() || !e || e < entries_.data() || e >= entries_.data() + entries_.size()) return nullptr;
    const auto& b = blocks_[static_cast<size_t>(e - entries_.data())];
    return b.set() ? &b : nullptr;
}

const uint8_t* PackVmmLoader::tensor_data(const TensorEntry* e) const {
    if (!e || !slab_ || e->data_offset < hdr_.data_offset) return nullptr;
    if (slab_offsets_.empty()) {
        return slab_ + (e->data_offset - hdr_.data_offset);
    }
    if (entries_.empty() || e < entries_.data() || e >= entries_.data() + entries_.size()) {
        return nullptr;
    }
    const size_t idx = static_cast<size_t>(e - entries_.data());
    if (idx >= slab_offsets_.size()) return nullptr;
    const size_t off = slab_offsets_[idx];
    if (off == std::numeric_limits<size_t>::max()) return nullptr;
    return slab_ + off;
}

bool PackVmmLoader::copy_tensor_to_host(const TensorEntry* e, std::vector<uint8_t>& out) const {
    if (!e) return false;
    if (is_tensor_skipped(e)) return false;
    if (e->data_nbytes == 0u) {
        out.clear();
        return true;
    }
    const uint8_t* ptr = tensor_data(e);
    if (!ptr) return false;
    out.resize(static_cast<size_t>(e->data_nbytes));
#if defined(DS41_CUDA_MALLOC_SLAB)
    if (slab_is_device_) {
        return cudaMemcpy(out.data(), ptr, out.size(), cudaMemcpyDeviceToHost) == cudaSuccess;
    }
#endif
    std::memcpy(out.data(), ptr, out.size());
    return true;
}

SectionSummary PackVmmLoader::section_summary(SectionKind sec) const {
    SectionSummary s{};
    for (const auto& e : entries_) {
        if (e.section != static_cast<uint32_t>(sec)) continue;
        ++s.total_tensors;
        s.total_bytes += e.data_nbytes;
        if (is_tensor_skipped(&e)) {
            ++s.skipped_tensors;
            s.skipped_bytes += e.data_nbytes;
        } else {
            ++s.loaded_tensors;
            s.loaded_bytes += e.data_nbytes;
        }
    }
    return s;
}

bool PackVmmLoader::validate_experts_bin(
    const std::string& experts_bin_path,
    ExpertsBinMeta& out,
    bool require_tp2_9mib_geometry,
    bool verify_boot_sha256,
    std::string* err_out
) const {
    const bool have_pack = (hdr_.version != 0u);
    const uint8_t* expected_sha = have_pack ? hdr_.checkpoint_sha256 : nullptr;
    const uint32_t expected_rank = have_pack ? hdr_.rank : ds41::tp2::kExpbAnyRank;
    const uint32_t expected_world = have_pack ? hdr_.world_size : 0u;
    return load_and_validate_experts_bin_meta(
        experts_bin_path, expected_sha, out, require_tp2_9mib_geometry,
        /*use_o_direct=*/true, /*require_mod8_align=*/true, verify_boot_sha256,
        expected_rank, expected_world, err_out);
}

bool PackVmmLoader::load_and_validate_experts_bin_meta(
    const std::string& experts_bin_path,
    const uint8_t* expected_checkpoint_sha256,
    ExpertsBinMeta& out,
    bool require_tp2_9mib_geometry,
    bool use_o_direct,
    bool require_mod8_align,
    bool verify_boot_sha256,
    uint32_t expected_rank,
    uint32_t expected_world_size,
    std::string* err_out
) {
    try {
        ds41::tp2::ExpbValidateOptions opts{};
        opts.expected_rank              = expected_rank;
        opts.expected_world_size        = expected_world_size;
        opts.expected_checkpoint_sha256 = expected_checkpoint_sha256;
        opts.require_mod8_align         = require_mod8_align;
        opts.require_tp2_9mib_geometry  = require_tp2_9mib_geometry;
        opts.use_o_direct               = use_o_direct;
        opts.allow_buffered_fallback    = true;

        ds41::tp2::Ds41ExpbIndex tmp_idx;
        if (!ds41::tp2::load_expb_index(experts_bin_path, tmp_idx, opts, err_out)) {
            return false;
        }
        if (verify_boot_sha256) {
            if (!ds41::tp2::verify_expb_boot_sha256(
                    experts_bin_path, tmp_idx, nullptr, err_out, use_o_direct)) {
                return false;
            }
        }
        out.index = std::move(tmp_idx);
        return true;
    } catch (...) {
        if (err_out) *err_out = "unexpected exception validating DS41EXPB";
        return false;
    }
}

} // namespace ds41::pack
