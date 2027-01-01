#pragma once
// include/ds41_host_pretouch.hpp — Read-only 1-byte-per-page CPU pre-touch before CUDA HtoD copies.
//
// On unified-memory / HMM systems (for example GB10 driver 620.x), cudaMemcpy / cudaMemcpyAsync
// from a cold or anonymous host virtual range into device memory can trigger page-by-page kernel
// ATS PTE fixups (`uvm_hmm_ats_pte_fixup`), stretching a 20 MiB weight transfer to ~4-5 seconds.
// Performing a read-only 1-byte-per-OS-page walk on the CPU immediately before the HtoD transfer
// populates valid CPU PTEs without mutating any weight bytes, restoring sub-millisecond transfers.
//
// Plain C++17, no CUDA dependency, always-on (zero env flags).

#include <cstddef>
#include <cstdint>
#include <unistd.h>

namespace ds41 {

inline size_t host_pretouch_page_size() noexcept {
    static const size_t kPage = []() noexcept -> size_t {
        const long ps = ::sysconf(_SC_PAGESIZE);
        return (ps > 0 && static_cast<size_t>(ps) <= (1ULL << 22))
            ? static_cast<size_t>(ps)
            : 4096u;
    }();
    return kPage;
}

// Read-only 1-byte-per-OS-page walk across [ptr, ptr + bytes).
//
// - Safe for ptr == nullptr or bytes == 0 (returns 0 without dereferencing).
// - Touches offset 0 and then every subsequent OS page boundary inside [ptr, ptr + bytes),
//   so every OS page overlapping the span is touched exactly once regardless of alignment or
//   tail length (e.g., an unaligned 2-byte span straddling a page boundary touches both pages).
// - Reads through `const volatile uint8_t*` so optimizing compilers cannot elide the loads.
// - Strictly read-only: never writes to the buffer.
// - Returns the number of page probe reads performed.
inline size_t pretouch_host_pages(
    const void* ptr,
    size_t bytes,
    size_t page_bytes_override = 0u
) noexcept {
    if (!ptr || bytes == 0u) return 0u;
    const size_t page = (page_bytes_override > 0u) ? page_bytes_override : host_pretouch_page_size();
    const auto* p = static_cast<const volatile uint8_t*>(ptr);
    uint8_t acc = p[0];
    size_t touches = 1u;
    if (bytes == 1u) {
        (void)acc;
        return touches;
    }

    const uintptr_t base = reinterpret_cast<uintptr_t>(ptr);
    size_t off = page - static_cast<size_t>(base % page);
    while (off < bytes) {
        acc ^= p[off];
        ++touches;
        if (bytes - off <= page) break;
        off += page;
    }
    (void)acc;
    return touches;
}

} // namespace ds41
