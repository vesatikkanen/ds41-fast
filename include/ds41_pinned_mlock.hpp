#pragma once

// ============================================================================
// include/ds41_pinned_mlock.hpp — Opt-In Best-Effort `mlock()` Pre-Touch
//   Helper (`DS41_PINNED_MLOCK`, default 0 = OFF)
//
// When opted in (`DS41_PINNED_MLOCK=1`), pre-touches and `mlock()`s large
// host-side DMA / registered buffers (e.g. host weight slabs before
// `cudaHostRegister`, pinned Engram / AllReduce staging buffers, and RDMA MR
// buffers) so unified-memory / OS page faults do not stall hot DMA paths.
//
// Safety guarantees:
//   - Default is `0` (OFF): zero syscalls, zero page touches, zero overhead.
//   - Strictly best-effort: on `ENOMEM` / `EPERM` / any OS error, logs a
//     concise warning to stderr and returns `locked = false` without failing
//     startup.
//   - Supports read-only slabs (`read_only = true`) via volatile reads only
//     (never writes to read-only mappings).
//   - Pure C++17 host header (zero CUDA dependency).
// ============================================================================

#include <cctype>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#if defined(__unix__) || defined(__APPLE__)
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace ds41::pinned_mlock {

struct MlockResult {
    bool   attempted     = false;
    bool   locked        = false;
    int    err_no        = 0;
    size_t aligned_bytes = 0u;
};

// Parses `DS41_PINNED_MLOCK`.
// Default when unset or empty: false (`0`).
// Accepts `0`/`false`/`off`/`no` (false) and `1`/`true`/`on`/`yes` (true),
// case-insensitive with optional surrounding ASCII whitespace.
// Any other value sets `*valid_out = false` and returns false (safe default).
inline bool parse_pinned_mlock_str(const char* v, bool* valid_out = nullptr) noexcept {
    if (valid_out) *valid_out = true;
    if (!v || v[0] == '\0') return false;
    while (*v != '\0' && std::isspace(static_cast<unsigned char>(*v))) ++v;
    if (*v == '\0') return false;

    auto ieq_trimmed = [](const char* s, const char* target) noexcept {
        while (*s != '\0' && *target != '\0') {
            if (std::tolower(static_cast<unsigned char>(*s)) !=
                std::tolower(static_cast<unsigned char>(*target))) {
                return false;
            }
            ++s;
            ++target;
        }
        if (*target != '\0') return false;
        while (*s != '\0' && std::isspace(static_cast<unsigned char>(*s))) ++s;
        return *s == '\0';
    };

    if (ieq_trimmed(v, "0") || ieq_trimmed(v, "false") ||
        ieq_trimmed(v, "off") || ieq_trimmed(v, "no")) {
        return false;
    }
    if (ieq_trimmed(v, "1") || ieq_trimmed(v, "true") ||
        ieq_trimmed(v, "on") || ieq_trimmed(v, "yes")) {
        return true;
    }
    if (valid_out) *valid_out = false;
    return false;
}

inline bool pinned_mlock_enabled_from_env() noexcept {
    static const bool enabled = []() noexcept {
        const char* raw = std::getenv("DS41_PINNED_MLOCK");
        bool valid = true;
        const bool on = parse_pinned_mlock_str(raw, &valid);
        if (!valid) {
            std::fprintf(stderr,
                "[ds41_pinned_mlock] invalid DS41_PINNED_MLOCK='%s' (expected 0 or 1); keeping default 0\n",
                raw ? raw : "");
        }
        return on;
    }();
    return enabled;
}

inline size_t os_page_size_bytes() noexcept {
#if defined(__unix__) || defined(__APPLE__)
    const long ps = ::sysconf(_SC_PAGESIZE);
    if (ps > 0 && (static_cast<size_t>(ps) & (static_cast<size_t>(ps) - 1u)) == 0u) {
        return static_cast<size_t>(ps);
    }
#endif
    return 4096u;
}

inline bool align_range_to_pages(
    void* ptr,
    size_t bytes,
    size_t page_size,
    void** aligned_ptr_out,
    size_t* aligned_len_out
) noexcept {
    if (!ptr || bytes == 0u || page_size == 0u || (page_size & (page_size - 1u)) != 0u) {
        return false;
    }
    const uintptr_t addr = reinterpret_cast<uintptr_t>(ptr);
    if (addr > UINTPTR_MAX - bytes) return false;
    const uintptr_t end = addr + bytes;
    const uintptr_t mask = static_cast<uintptr_t>(page_size - 1u);
    const uintptr_t aligned_start = addr & ~mask;
    if (end > UINTPTR_MAX - mask) return false;
    const uintptr_t aligned_end = (end + mask) & ~mask;
    if (aligned_end <= aligned_start) return false;
    if (aligned_ptr_out) *aligned_ptr_out = reinterpret_cast<void*>(aligned_start);
    if (aligned_len_out) *aligned_len_out = static_cast<size_t>(aligned_end - aligned_start);
    return true;
}

// Pre-touches one byte per page across `[ptr, ptr + bytes)` without altering
// buffer contents. Uses volatile loads only when `read_only == true` so it is
// safe on read-only weight mappings.
inline uint8_t pretouch_pages(void* ptr, size_t bytes, bool read_only, size_t page_size = 0u) noexcept {
    if (!ptr || bytes == 0u) return 0u;
    const size_t step = (page_size > 0u) ? page_size : os_page_size_bytes();
    uint8_t sink = 0u;
    if (read_only) {
        const volatile uint8_t* p = static_cast<const volatile uint8_t*>(ptr);
        for (size_t off = 0u; off < bytes; off += step) {
            sink ^= p[off];
        }
        sink ^= p[bytes - 1u];
    } else {
        volatile uint8_t* p = static_cast<volatile uint8_t*>(ptr);
        for (size_t off = 0u; off < bytes; off += step) {
            const uint8_t v = p[off];
            p[off] = v;
            sink ^= v;
        }
        const uint8_t last = p[bytes - 1u];
        p[bytes - 1u] = last;
        sink ^= last;
    }
    return sink;
}

// Best-effort pre-touch + `mlock()` over `[ptr, ptr + bytes)`.
// Never aborts or fails callers on `ENOMEM` / `EPERM`.
inline MlockResult best_effort_mlock_range(
    void* ptr,
    size_t bytes,
    const char* tag = nullptr,
    bool pre_touch = true,
    bool read_only = false,
    bool log_failure = true
) noexcept {
    MlockResult res{};
    if (!ptr || bytes == 0u) return res;
    const size_t page_size = os_page_size_bytes();
    void* aligned_ptr = nullptr;
    size_t aligned_len = 0u;
    if (!align_range_to_pages(ptr, bytes, page_size, &aligned_ptr, &aligned_len)) {
        res.attempted = true;
        res.err_no = EINVAL;
        return res;
    }
    res.aligned_bytes = aligned_len;
    if (pre_touch) {
        (void)pretouch_pages(ptr, bytes, read_only, page_size);
    }
#if defined(__unix__) || defined(__APPLE__)
    res.attempted = true;
    if (::mlock(aligned_ptr, aligned_len) == 0) {
        res.locked = true;
        res.err_no = 0;
        return res;
    }
    res.locked = false;
    res.err_no = errno;
    if (log_failure) {
        const char* reason = (res.err_no == ENOMEM)
            ? "ENOMEM (RLIMIT_MEMLOCK / low free RAM)"
            : ((res.err_no == EPERM)
                   ? "EPERM (insufficient privilege for mlock)"
                   : std::strerror(res.err_no));
        std::fprintf(stderr,
            "[ds41_pinned_mlock] warning: mlock(%s, %.2f MiB) failed: %s; continuing without mlock\n",
            tag ? tag : "host_buf",
            static_cast<double>(aligned_len) / (1024.0 * 1024.0),
            reason ? reason : "unknown");
    }
    return res;
#else
    (void)tag;
    (void)log_failure;
    return res;
#endif
}

inline void best_effort_munlock_range(void* ptr, size_t bytes) noexcept {
    if (!ptr || bytes == 0u) return;
#if defined(__unix__) || defined(__APPLE__)
    void* aligned_ptr = nullptr;
    size_t aligned_len = 0u;
    if (align_range_to_pages(ptr, bytes, os_page_size_bytes(), &aligned_ptr, &aligned_len)) {
        (void)::munlock(aligned_ptr, aligned_len);
    }
#endif
}

// Opt-in entry point controlled by `DS41_PINNED_MLOCK` (default 0 = no-op).
inline MlockResult maybe_mlock_before_register(
    void* ptr,
    size_t bytes,
    const char* tag = nullptr,
    bool read_only = false
) noexcept {
    if (!pinned_mlock_enabled_from_env()) {
        return MlockResult{};
    }
    return best_effort_mlock_range(ptr, bytes, tag, /*pre_touch=*/true, read_only, /*log_failure=*/true);
}

} // namespace ds41::pinned_mlock
