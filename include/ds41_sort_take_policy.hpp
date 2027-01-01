#pragma once

// ============================================================================
// include/ds41_sort_take_policy.hpp: detect the kernel compaction cliff while
// taking 2 MiB pages in ds41_sort_memory.cuh.
//
// Normal 2 MiB cuMemCreate calls take ~0.018 ms from the driver pool
// (KReclaimable) or ~0.048 ms from free Linux order-9 blocks. Once both are
// exhausted, each 2 MiB cuMemCreate enters Linux direct compaction (tens to
// hundreds of ms, averaging ~170-210 ms on fragmented memory with repeated
// compaction stalls). Once at least 9/10 of the target pages are already held,
// stop as soon as sustained slow creates confirm the cliff instead of burning
// seconds and thousands of failed compactions.
// ============================================================================

#include <cstddef>

namespace ds41::sort_memory {

struct TakeCliffWatch {
    static constexpr double kSlowCreateMs     = 10.0;  // >200x slower than a free order-9 page
    static constexpr double kCliffAccumMs     = 150.0; // sustained slow-create time in current window
    static constexpr int    kCliffSlowCreates = 4;     // ignores isolated OS preemption pauses

    int    slow_calls = 0;
    double slow_ms    = 0.0;

    void reset_window() noexcept {
        slow_calls = 0;
        slow_ms    = 0.0;
    }

    bool observe(double create_ms, size_t taken, size_t most, size_t min_pages = 0) noexcept {
        if (create_ms >= kSlowCreateMs) {
            ++slow_calls;
            slow_ms += create_ms;
        }
        return most > 0 && taken >= min_pages && taken * 10 >= most * 9 &&
               slow_calls >= kCliffSlowCreates && slow_ms >= kCliffAccumMs;
    }
};

} // namespace ds41::sort_memory
