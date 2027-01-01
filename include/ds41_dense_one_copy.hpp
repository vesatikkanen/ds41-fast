#pragma once
// The large dense matrices in memory once, packed (DS41_DENSE_ONE_COPY, one and two nodes).
//
// wq_b, wo_a, wo_b and the W2 of the shared expert are 123 MiB per layer. Decode reads them packed (ds41_z2b_mxfp8.hpp),
// 11 % smaller. Prefill needs the raw bytes. A second copy of all layers would take the room of 280 experts. So only the
// packed copy stays, and a prefill unpacks the layer that it works on into one buffer on the GPU.
//
//   start    HostStore takes the raw weights from the pack loader and keeps them in host memory. The runtime packs
//            matrix after matrix, unpacks each again, compares every byte and frees the raw one. All of this happens
//            before the expert slots are counted. A matrix that no packed kernel can read stays raw on the GPU.
//   reading  The weight pointer of a packed matrix is null. A pass that needs raw bytes asks the runtime first
//            (Ds41Tp4Runtime::DenseRaw). That unpacks the layer if the buffer holds another one, and sets the pointers
//            until the kernels are launched. Who forgets to ask reads address 0 and stops, never another layer.
//   order    BufferOwner says who has to wait for whom. Attention and shared expert have a part of the buffer each.
//   halves   With two nodes decode reads the half of its own heads. In the encoder layers prefill needs both halves, so each
//            half is packed on its own.
//   short    A prefill kernel call with up to 48 rows uses the packed kernels of decode instead and unpacks nothing. They
//            give the same bytes as its own kernels (tests/test_dense_one_copy_gpu.cu). The rows are those of the call:
//            all prompts that are read together, or the last few rows of a long one.
//
// The scales stay raw, the packed kernels read the same ones. Plain C++17, no CUDA.

#include "ds41_config.h"
#include "ds41_pack.h"
#include "ds41_startup_agree.hpp"
#include "ds41_tp_layout.hpp"
#include "ds41_vmm_loader.hpp"

#include <execinfo.h>
#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <string_view>
#include <vector>

namespace ds41::dense_one {

inline constexpr int  kPackedPrefillRows = 48; // the packed kernels take no more

enum Kind : int { kWqB, kWoA, kWoB, kSharedW2, kKinds };
enum Group : int { kAttn, kShared, kGroups }; // what one sublayer reads, and what is unpacked together
constexpr Group group_of(int kind) noexcept { return kind == kSharedW2 ? kShared : kAttn; }
constexpr const char* kind_name(int kind) noexcept {
    return kind == kWqB ? "wq_b" : kind == kWoA ? "wo_a" : kind == kWoB ? "wo_b" : "shared_w2";
}

struct Decision {
    bool        on   = false;
    const char* note = nullptr; // why a request has no effect
};

// `env` is DS41_DENSE_ONE_COPY, on by default where it applies. Prefill with several layers in work at a time (ping-pong,
// paired 32K) does not run with NVMe expert offload, and one buffer would not be enough for it.
inline constexpr Decision decide(int world_size, bool nvme_offload, const char* env) noexcept {
    const bool small = world_size == 1 || world_size == 2;
    if (!parse_bool_with_default(env, small && nvme_offload)) return {};
    if (!small) return {false, "applies to one and two nodes only"};
    if (!nvme_offload) return {false, "needs the experts on the drive"};
    return {true, nullptr};
}

// StartupAgreement::settings: a node with raw matrices has another speed and another number of experts in memory.
inline constexpr uint32_t startup_settings(int world_size, bool on) noexcept {
    return world_size == 2 && !on ? STARTUP_SETTING_DENSE_RAW : 0u;
}

// Startup consensus wait while peers finish dense-one-copy packing (DS41_STARTUP_PACK_WAIT_SEC).
// Applies only during Ds41Tp4Runtime::init() when dense packing is active; normal inference timeouts stay unchanged.
inline constexpr const char* kStartupPackWaitEnv        = "DS41_STARTUP_PACK_WAIT_SEC";
inline constexpr int         kStartupPackWaitDefaultSec = 180;
inline constexpr int         kStartupPackWaitMinSec     = 5;
inline constexpr int         kStartupPackWaitMaxSec     = 600;

inline int startup_pack_wait_sec_from_str(const char* env, bool* changed = nullptr) noexcept {
    if (changed) *changed = false;
    if (!env || !*env) return kStartupPackWaitDefaultSec;
    for (const char* p = env; *p; ++p) {
        if (*p < '0' || *p > '9') {
            if (changed) *changed = true;
            return kStartupPackWaitDefaultSec;
        }
    }
    errno = 0;
    char* end = nullptr;
    const unsigned long long parsed = std::strtoull(env, &end, 10);
    if (end == env || !end || *end != '\0') {
        if (changed) *changed = true;
        return kStartupPackWaitDefaultSec;
    }
    if (errno == ERANGE || parsed > static_cast<unsigned long long>(kStartupPackWaitMaxSec)) {
        if (changed) *changed = true;
        return kStartupPackWaitMaxSec;
    }
    if (parsed < static_cast<unsigned long long>(kStartupPackWaitMinSec)) {
        if (changed) *changed = true;
        return kStartupPackWaitMinSec;
    }
    return static_cast<int>(parsed);
}

inline int startup_pack_wait_sec_from_env(bool* changed = nullptr) noexcept {
    return startup_pack_wait_sec_from_str(std::getenv(kStartupPackWaitEnv), changed);
}

inline int64_t startup_pack_wait_ms_from_str(const char* env, bool* changed = nullptr) noexcept {
    return static_cast<int64_t>(startup_pack_wait_sec_from_str(env, changed)) * 1000LL;
}

inline int64_t startup_pack_wait_ms_from_env(bool* changed = nullptr) noexcept {
    return startup_pack_wait_ms_from_str(std::getenv(kStartupPackWaitEnv), changed);
}

// Restores the default host-exchange wait on every exit path (success, error, or exception).
template <class Cluster>
class ScopedHostWait {
public:
    ScopedHostWait(Cluster& cluster, bool active, int64_t wait_ms) noexcept
        : cluster_(cluster), active_(active && wait_ms > 0) {
        if (active_) cluster_.set_host_wait_ms(wait_ms);
    }
    ~ScopedHostWait() noexcept {
        if (active_) cluster_.set_host_wait_ms(0);
    }
    ScopedHostWait(const ScopedHostWait&)            = delete;
    ScopedHostWait& operator=(const ScopedHostWait&) = delete;

    bool active() const noexcept { return active_; }

private:
    Cluster& cluster_;
    bool     active_ = false;
};

// ---- The weight pointer --------------------------------------------------------------------------------------------
// A test build (DS41_CHECK_DENSE_READS) stops at every read of a pointer that is not there and names the caller.
#if defined(DS41_CHECK_DENSE_READS)
[[noreturn]] inline void missing_weight() {
    std::fprintf(stderr, "[ds41_dense] FATAL: a pass reads a packed matrix that is not unpacked\n");
    void* at[48];
    ::backtrace_symbols_fd(at, ::backtrace(at, 48), 2);
    std::abort();
}
struct WeightPtr {
    const uint8_t* p    = nullptr;
    bool           must = false; // a packed matrix: null means "not unpacked now"
    constexpr WeightPtr() = default;
    constexpr WeightPtr(const uint8_t* q) : p(q) {}
    WeightPtr& operator=(const uint8_t* q) noexcept { p = q; return *this; }
    operator const uint8_t*() const {
        if (must && !p) missing_weight();
        return p;
    }
    constexpr bool set() const noexcept { return p != nullptr; }
};
constexpr bool is_set(const WeightPtr& w) noexcept { return w.set(); }
inline void mark(WeightPtr& w) noexcept { w.must = true; }
inline uintptr_t bits(const WeightPtr& w) noexcept { return reinterpret_cast<uintptr_t>(w.p); }
#else
using WeightPtr = const uint8_t*;
constexpr bool is_set(const uint8_t* w) noexcept { return w != nullptr; }
inline void mark(WeightPtr&) noexcept {}
#endif
// The address of a weight, for a check of its alignment.
inline uintptr_t bits(const uint8_t* w) noexcept { return reinterpret_cast<uintptr_t>(w); }

// ---- Names ---------------------------------------------------------------------------------------------------------
struct Id {
    int layer = -1;
    int kind  = -1;
    constexpr bool valid() const noexcept { return kind >= 0; }
};

// "layers.7.attn.wq_b.weight". The draft layers ("mtp.") are not among them.
inline Id id_of(std::string_view name) noexcept {
    const auto take = [&name](std::string_view prefix) noexcept {
        if (name.substr(0, prefix.size()) != prefix) return false;
        name.remove_prefix(prefix.size());
        return true;
    };
    if (!take("layers.")) return {};
    int    layer  = 0;
    size_t digits = 0;
    for (; digits < name.size() && digits < 3u && name[digits] >= '0' && name[digits] <= '9'; ++digits) {
        layer = layer * 10 + (name[digits] - '0');
    }
    name.remove_prefix(digits);
    if (digits == 0u || layer >= kNumLayers) return {};
    if (name == ".attn.wq_b.weight") return {layer, kWqB};
    if (name == ".attn.wo_a.weight") return {layer, kWoA};
    if (name == ".attn.wo_b.weight") return {layer, kWoB};
    if (name == ".ffn.shared_experts.w2.weight") return {layer, kSharedW2};
    return {};
}
inline Id id_of(const pack::TensorEntry& e) noexcept { return id_of(std::string_view(e.name, strnlen(e.name, sizeof(e.name)))); }

// What the packing has freed and MemAvailable does not show yet, because it is in the lists that the kernel keeps for each CPU.
// All numbers in MiB, 0: not read. At most what was missing right after the packing, and what is missing now.
struct Unseen {
    uint64_t expect = 0u; // MemAvailable after the packing if it showed everything
    uint64_t lists  = 0u; // in the lists before the packing
    uint64_t most   = 0u;
    static constexpr uint64_t over(uint64_t a, uint64_t b) noexcept { return a > b ? a - b : 0u; }
    void packed(uint64_t before, uint64_t freed, uint64_t taken, uint64_t after, uint64_t lists_after) noexcept {
        expect = before == 0u || after == 0u ? 0u : over(before + freed, taken);
        most   = std::min(over(expect, after), over(lists_after, lists));
    }
    uint64_t now(uint64_t available, uint64_t lists_now) const noexcept {
        return available == 0u ? 0u : std::min({most, over(expect, available), over(lists_now, lists)});
    }
};

// Free memory in the lists that the kernel keeps for each CPU. The next allocation can have it, but MemAvailable leaves it
// out. After the packing that is up to 770 MiB, and it takes minutes until the lists are short again.
inline uint64_t cpu_list_mib(const char* zoneinfo = "/proc/zoneinfo") noexcept {
    std::FILE* const f = std::fopen(zoneinfo, "r");
    if (!f) return 0u;
    char               line[256];
    unsigned long long pages = 0u, n = 0u;
    while (std::fgets(line, sizeof line, f)) if (std::sscanf(line, " count: %llu", &n) == 1) pages += n;
    (void)std::fclose(f);
    return pages * static_cast<unsigned long long>(::sysconf(_SC_PAGESIZE)) >> 20;
}

// ---- The raw weights during the start ------------------------------------------------------------------------------
class HostStore final : public pack::ExternalTensorSink {
public:
    struct Matrix {
        uint8_t*          raw   = nullptr; // host memory, until the matrix is packed or placed
        pack::TensorBlock block{};         // the part of the tensor that this node keeps, or all of it
        uint64_t          have  = 0u;
        bool              taken = false;   // the loader has left it out of the slab
        bool              cut   = false;
        uint64_t bytes() const noexcept { return block.rows * block.cols; }
    };
    using BlockOf = pack::TensorBlock (*)(const pack::TensorEntry& e, int rank, int world) noexcept;

    bool started = false; // a runtime has packed the matrices. A second one on the same weights finds nothing to pack.

    HostStore() = default;
    // As PackLoadOptions::block_of. The loader does not cut what goes to a sink.
    void configure(BlockOf block_of, int rank, int world) noexcept { block_of_ = block_of; rank_ = rank; world_ = world; }
    ~HostStore() {
        for (auto& l : m_) for (auto& x : l) drop(x);
    }
    HostStore(const HostStore&)            = delete;
    HostStore& operator=(const HostStore&) = delete;

    bool wants(const pack::TensorEntry& e) const noexcept override {
        return e.dtype == pack::DTYPE_F8_E4M3 && e.ndim == 2u && e.shape[0] != 0u && e.shape[0] % 32u == 0u &&
               e.shape[1] != 0u && e.shape[1] % 64u == 0u && e.data_nbytes == e.shape[0] * e.shape[1] && id_of(e).valid();
    }
    bool absorb(const pack::TensorEntry& e, uint64_t off, const uint8_t* src, size_t n) override {
        const Id id = id_of(e);
        if (!id.valid()) return false;
        Matrix& x = m_[static_cast<size_t>(id.layer)][static_cast<size_t>(id.kind)];
        if (!x.taken) {
            const pack::TensorBlock whole{0u, e.shape[0], 0u, e.shape[1]};
            pack::TensorBlock       b = block_of_ ? block_of_(e, rank_, world_) : pack::TensorBlock{};
            const bool              cut = b.set();
            if (!cut) b = whole;
            b.of_rows = whole.rows;
            b.of_cols = whole.cols;
            if (((b.row | b.rows | b.col | b.cols) % 32u) != 0u || b.row + b.rows > whole.rows || b.col + b.cols > whole.cols) return false;
            void* const p = ::mmap(nullptr, static_cast<size_t>(b.rows * b.cols), PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
            if (p == MAP_FAILED) return false;
            x = Matrix{static_cast<uint8_t*>(p), b, 0u, true, cut};
        }
        part_.resize(std::max(part_.size(), n));
        const auto got = pack::copy_block_part(x.block, e.shape[1], 1u, off, src, n, part_.data());
        if (got.n == 0u) return true;
        if (got.off != x.have || got.n > x.bytes() - x.have) return false; // a tensor comes from front to back, once
        std::memcpy(x.raw + got.off, part_.data(), got.n);
        x.have += got.n;
        return true;
    }

    // The matrix behind a tensor of the pack, or null if the loader has placed it as usual.
    const Matrix* find(const pack::TensorEntry& e) const noexcept {
        const Id id = id_of(e);
        return id.valid() ? find(id.layer, id.kind) : nullptr;
    }
    const Matrix* find(int layer, int kind) const noexcept {
        if (layer < 0 || layer >= kNumLayers || kind < 0 || kind >= kKinds) return nullptr;
        const Matrix& x = m_[static_cast<size_t>(layer)][static_cast<size_t>(kind)];
        return x.taken && x.have == x.bytes() ? &x : nullptr;
    }
    void free_raw(int layer, int kind) noexcept { drop(m_[static_cast<size_t>(layer)][static_cast<size_t>(kind)]); }
    // The first matrix that has no view, because its layer is not complete in the pack, or that did not come whole.
    Id unconnected() const noexcept {
        for (int L = 0; L < kNumLayers; ++L) {
            for (int k = 0; k < kKinds; ++k) {
                const Matrix& x = m_[static_cast<size_t>(L)][static_cast<size_t>(k)];
                if (x.taken && (x.have != x.bytes() || !views_[static_cast<size_t>(L)][static_cast<size_t>(k)].weight)) return {L, k};
            }
        }
        return {};
    }
    // After the last tensor of the pack.
    void loaded() noexcept { std::vector<uint8_t>().swap(part_); }
    uint64_t raw_bytes() const noexcept {
        uint64_t n = 0u;
        for (const auto& l : m_) for (const auto& x : l) n += x.raw ? x.bytes() : 0u;
        return n;
    }

    // The view of a matrix. Its weight pointer is set while the layer is unpacked. Nobody may keep a copy of it.
    struct View { WeightPtr* weight = nullptr; bool* packed_only = nullptr; };
    void connect(int layer, int kind, View v) noexcept {
        mark(*v.weight);
        *v.packed_only = true;
        views_[static_cast<size_t>(layer)][static_cast<size_t>(kind)] = v;
    }
    void point(int layer, int kind, const uint8_t* at) noexcept {
        *views_[static_cast<size_t>(layer)][static_cast<size_t>(kind)].weight = at;
    }
    // The matrix lives at `at` for good, as if the loader had placed it.
    void stays_raw(int layer, int kind, const uint8_t* at) noexcept {
        point(layer, kind, at);
        *views_[static_cast<size_t>(layer)][static_cast<size_t>(kind)].packed_only = false;
        free_raw(layer, kind);
    }
    // Before the memory of such a matrix is freed.
    void gone(int layer, int kind) noexcept { point(layer, kind, nullptr); }

private:
    static void drop(Matrix& x) noexcept {
        if (x.raw) ::munmap(x.raw, static_cast<size_t>(x.bytes()));
        x.raw = nullptr;
    }
    BlockOf              block_of_ = nullptr;
    int                  rank_ = 0, world_ = 1;
    std::vector<uint8_t> part_; // one piece of the file, cut
    std::array<std::array<Matrix, kKinds>, kNumLayers> m_{};
    std::array<std::array<View, kKinds>, kNumLayers>   views_{};
};

// ---- The buffer ----------------------------------------------------------------------------------------------------
// Each kind has a fixed place, large enough for the largest layer. Recorded graphs keep these addresses.
struct Layout {
    static constexpr uint64_t kAlign = 64u << 10;
    std::array<uint64_t, kKinds> at{};
    uint64_t                     bytes = 0u;
};
inline Layout layout_of(const HostStore& s) noexcept {
    Layout l{};
    for (int k = 0; k < kKinds; ++k) {
        uint64_t most = 0u;
        for (int L = 0; L < kNumLayers; ++L) {
            const auto* x = s.find(L, k);
            most = std::max(most, x ? x->bytes() : 0u);
        }
        l.at[static_cast<size_t>(k)] = l.bytes;
        l.bytes += (most + Layout::kAlign - 1u) / Layout::kAlign * Layout::kAlign;
    }
    return l;
}

// Which layer one part of the buffer holds, and who must wait for whom. Streams are compared, never used.
class BufferOwner {
public:
    struct Steps {
        bool wait_readers = false; // for the last readers of the part, which run on another stream
        bool unpack       = false;
        bool wait_unpack  = false; // the layer is in the part or on its way, written by another stream
    };
    // Before kernels on `stream` read `layer`. While a graph is recorded the unpacking always becomes a part of it.
    Steps begin(int layer, const void* stream, bool recording) noexcept {
        if (recording) {
            recorded_ = true;
            return {false, true, false};
        }
        Steps s{};
        s.wait_readers = reader_ != nullptr && reader_ != stream;
        s.unpack       = held_ != layer;
        // Also before the next unpacking: nobody may have read this one yet.
        s.wait_unpack  = writer_ != nullptr && writer_ != stream && reader_ == nullptr;
        if (s.unpack) {
            held_   = layer;
            writer_ = stream;
            reader_ = nullptr;
        }
        return s;
    }
    // The readers on `stream` are launched, or one of them has failed. They came after the unpacking and all earlier
    // readers, so from here on it is enough to wait for them.
    void end(const void* stream, bool recording) noexcept {
        if (!recording) reader_ = stream;
    }
    // A graph with an unpacking in it has started on `stream`, or something went wrong.
    void forget(const void* stream) noexcept {
        held_   = -1;
        reader_ = stream;
    }
    bool recorded() const noexcept { return recorded_; }
    int  held() const noexcept { return held_; }

private:
    int         held_     = -1;
    const void* writer_   = nullptr;
    const void* reader_   = nullptr;
    bool        recorded_ = false;
};

} // namespace ds41::dense_one
