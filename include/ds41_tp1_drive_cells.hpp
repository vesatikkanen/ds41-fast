// DS41_TP1_ROTATE_SLOTS: a few resident slots of every layer lie in memory that the drive can write. An expert that was
// just read becomes resident where it lies: its buffer and such a slot swap addresses, and nobody copies 18 MB.
//
// A cell is one block of that memory. It never moves. This table says which cell every position has at the moment: the first
// slots() resident slots of each layer, the ring for misses and the ring for read-ahead. Together the positions are a permutation
// of the cells. Only the thread that serves the misses swaps, behind a complete read and before it reports the request as
// done. Everybody else reads the table when no request is open.
#pragma once

#include "ds41_tp2_expert_cache.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <utility>
#include <vector>

#include <sys/resource.h>

namespace ds41::tp2 {

inline constexpr uint32_t kRotateSlotsMax = 16u;

inline constexpr uint32_t kRotateSlotsDefault = 8u; // one node, +0.9 % tokens per second

inline bool keep_guesses_from_env(int world_size, const char* env) noexcept {
    return world_size == 1 && env && env[0] == '1' && env[1] == '\0';
}

inline uint32_t rotate_limit(const char* env, uint32_t limit) noexcept {
    uint32_t n = 0u;
    for (; env && *env; ++env) {
        if (*env < '0' || *env > '9') return 0u;
        n = std::min(limit, 10u * n + static_cast<uint32_t>(*env - '0'));
    }
    return n;
}

// DS41_TP1_ROTATE_SLOTS: how many resident slots of each layer the drive can write, 8 if unset. 0 and any other number of nodes than one: none.
inline uint32_t rotate_slots_from_env(int world_size, const char* env) noexcept {
    if (world_size != 1) return 0u;
    if (env == nullptr || env[0] == '\0') return kRotateSlotsDefault;
    return rotate_limit(env, kRotateSlotsMax);
}

// The two io_uring rings lock about 11 GiB more with 8 slots. The kernel counts that for all programs of this user together, so with
// any limit another program could make the start fail. Without one it never fails for that reason.
inline bool may_lock_everything() noexcept {
    rlimit l{};
    return getrlimit(RLIMIT_MEMLOCK, &l) == 0 && l.rlim_cur == RLIM_INFINITY;
}

// Their memory lies in slabs of at most one registered buffer.
inline uint32_t writable_slots_in_slab(uint64_t slot_bytes) noexcept { return static_cast<uint32_t>(kMaxRegisteredBufBytes / slot_bytes); }
inline uint32_t writable_slab_count(uint32_t slots_per_layer, uint64_t slot_bytes) noexcept {
    const uint32_t most = writable_slots_in_slab(slot_bytes);
    return (kNumLayers * slots_per_layer + most - 1u) / most;
}

// Prompts may borrow half of the slots of a layer.
inline bool rotate_slots_fit(uint32_t slots, uint32_t min_cap) noexcept { return min_cap >= 2u * slots; }

// Why it stays off, nullptr if it can run. The server then works as without it and says so.
// `min_cap`: the fewest slots of a layer, the largest number as long as nobody knows it. `places_for_misses`: how many experts one
// request can read. The widest step on the decode path has a sixth of the smaller of the two in rows. The slots can cost a layer a
// place, so they run only where that does not make the step narrower.
inline const char* rotate_slots_refusal(uint32_t slots, bool compact_file, bool prompts_stream, bool locks_everything,
                                        uint32_t min_cap = std::numeric_limits<uint32_t>::max(), uint32_t places_for_misses = 0u) noexcept {
    if (slots == 0u) return nullptr;
    if (!compact_file) return "needs a compact expert file and the pool of mode A";
    if (!prompts_stream) return "needs DS41_PREFILL_STREAM=1 and DS41_TP2_PREFILL_EID_WAVE=1";
    if (!rotate_slots_fit(slots, min_cap)) return "needs more RAM, or a smaller number: prompts may borrow half of the slots of a layer";
    if (min_cap / kTopK < places_for_misses / kTopK) return "needs more RAM: with so few experts in it, it could make the widest step narrower";
    if (!locks_everything) return "needs no limit for locked memory (`ulimit -l` has to say unlimited)";
    return nullptr;
}

// DS41_TP1_ROTATE_BEHIND_MIB: the experts that move are copied in front of the wait for the drive, beside the resident experts.
// That takes the GPU about 0.17 ms for each. If read-ahead has left less than this many MiB of the first part (W1 and W3) for
// each of them, the first part is there sooner than that, and they are copied behind it with the rest. 0, the default: always in front.
inline constexpr uint32_t kRotateBehindMibMax = 64u;
inline uint64_t rotate_behind_from_env(const char* env) noexcept {
    return uint64_t{rotate_limit(env, kRotateBehindMibMax)} << 20;
}
inline bool movers_go_behind(uint32_t movers, uint64_t first_part_left, uint64_t bytes_each) noexcept {
    return first_part_left < movers * bytes_each;
}

struct DriveCell {
    uint8_t* ptr       = nullptr;
    uint16_t buf       = std::numeric_limits<uint16_t>::max(); // registered buffer of the ring for misses
    uint16_t sweep_buf = std::numeric_limits<uint16_t>::max(); // ... and of the ring for prompts
};

inline void append_cells(std::vector<DriveCell>& cells, uint8_t* base, uint32_t count, uint64_t bytes, uint16_t buf, uint16_t sweep_buf) {
    for (uint32_t i = 0u; i < count; ++i) cells.push_back({base + i * bytes, buf, sweep_buf});
}

class DriveCells {
public:
    enum class Ring : uint8_t { Miss, Ahead };
    static constexpr uint32_t kNone = std::numeric_limits<uint32_t>::max();

    // `cells`: first those of the resident slots, layer by layer, then the ring for misses, then read-ahead.
    bool init(uint32_t slots, uint32_t misses, uint32_t ahead, std::vector<DriveCell> cells) {
        *this = DriveCells{};
        if (slots > kRotateSlotsMax || misses > kNumExperts || ahead > kNumExperts) return false;
        if (slots == 0u || misses == 0u || cells.size() != size_t{kNumLayers} * slots + misses + ahead) return false;
        for (const DriveCell& c : cells) {
            if (c.ptr == nullptr) return false;
        }
        slots_  = slots;
        misses_ = misses;
        ahead_  = ahead;
        cells_  = std::move(cells);
        at_.resize(cells_.size());
        for (uint32_t i = 0u; i < at_.size(); ++i) at_[i] = i;
        left_.assign(cells_.size(), Left{});
        return true;
    }

    explicit operator bool() const noexcept { return slots_ != 0u; }
    uint32_t slots() const noexcept { return slots_; } // resident slots 0 .. slots() - 1 of every layer
    uint32_t misses() const noexcept { return misses_; }
    uint32_t ahead() const noexcept { return ahead_; }
    uint64_t version() const noexcept { return version_; } // changes with every swap

    // One of the two rings does not know the memory of the slots, so nothing may swap any more: each position keeps the cell that it
    // has, the drive never writes into a slot, and new experts are copied there. Only at the start.
    void never_swap() noexcept { may_swap_ = false; }
    bool may_swap() const noexcept { return may_swap_; }

    const DriveCell& home(uint32_t layer, uint32_t slot) const noexcept { return cells_[at_[home_at(layer, slot)]]; }
    const DriveCell& ring(Ring r, uint32_t position) const noexcept { return cells_[at_[ring_at(r, position)]]; }

    // The position's cell becomes the slot, and the slot's cell goes to the position. `stays`: an expert whose pointer still
    // names the slot's old cell, until its copy is done. A victim has no pointer any more.
    void swap(uint32_t layer, uint32_t slot, Ring r, uint32_t position, uint16_t stays = kInvalidExpert) noexcept {
        uint32_t& home = at_[home_at(layer, slot)];
        uint32_t& free = at_[ring_at(r, position)];
        left_[free]    = Left{};
        left_[home]    = Left{layer, stays};
        std::swap(home, free);
        ++version_;
    }

    // Who may still be read from the cell of this position. Asked before the drive writes it: if the pointer of that expert
    // still names the cell, its copy never arrived.
    struct Left {
        uint32_t layer = 0u;
        uint16_t eid   = kInvalidExpert;
    };
    Left left_in(Ring r, uint32_t position) const noexcept { return left_[at_[ring_at(r, position)]]; }
    void forget_left(Ring r, uint32_t position) noexcept { left_[at_[ring_at(r, position)]] = Left{}; }

    // Every cell has exactly one position.
    bool is_whole() const noexcept {
        std::array<bool, kNumLayers * kRotateSlotsMax + 2u * kNumExperts> seen{};
        for (const uint32_t c : at_) {
            if (c >= cells_.size() || seen[c]) return false;
            seen[c] = true;
        }
        return at_.size() == cells_.size();
    }

private:
    size_t home_at(uint32_t layer, uint32_t slot) const noexcept { return size_t{layer} * slots_ + slot; }
    size_t ring_at(Ring r, uint32_t position) const noexcept {
        // Shared read-ahead wraps once into the Miss ring. Both names always resolve to the same position.
        const size_t base = size_t{kNumLayers} * slots_;
        if (r == Ring::Miss) return base + position;
        return base + (position < ahead_ ? misses_ + position : position - ahead_);
    }

    uint32_t slots_ = 0u, misses_ = 0u, ahead_ = 0u;
    uint64_t version_ = 0ULL;
    bool     may_swap_ = true;
    std::vector<DriveCell> cells_;
    std::vector<uint32_t>  at_;   // position -> cell
    std::vector<Left>      left_; // cell -> expert
};

// Opens a ring that has to know the memory of the slots, too. `bufs` has it behind the first `without` buffers. If io_uring does not
// accept all of them, only the first are used, as without DS41_TP1_ROTATE_SLOTS, and the slots stay where they are.
template <typename Buf, typename Open>
bool open_ring_with_cells(DriveCells& cells, std::vector<Buf>& bufs, size_t without, Open&& open) {
    if (open()) return true;
    if (bufs.size() <= without) return false;
    bufs.erase(bufs.begin() + static_cast<std::ptrdiff_t>(without), bufs.end());
    cells.never_swap();
    return open();
}

// The list of the ring for prompts, which opens second: behind its own buffers the memory of the slots and of read-ahead, unless the
// ring for misses has refused the slots. Then nothing swaps, and prompts read into their own places and the staging ring only.
// Returns how many buffers are its own.
template <typename Buf>
size_t add_cells_for_prompts(const DriveCells& cells, std::vector<Buf>& bufs, const std::vector<Buf>& memory) {
    const size_t own = bufs.size();
    if (cells.may_swap()) bufs.insert(bufs.end(), memory.begin(), memory.end());
    return own;
}

enum class RingPairResult : uint8_t {
    Ok = 0u,
    PrimaryFailed,
    SecondaryFailed,
    PrimaryReopenFailed,
    PrimaryQuarantined,
    SecondaryQuarantined,
};

// Opens both io_uring rings with optional DS41_TP1_ROTATE_SLOTS extra buffers (`decode_bufs[decode_without..)` and
// `prompt_extra`). If the prompt ring refuses its extra buffers after the decode ring accepted them, closes the decode
// ring FIRST (releasing its extra registrations), checks that neither ring quarantined buffers, drops extra buffers from
// both lists, disables swapping, reopens the decode ring, and retries the prompt ring.
template <typename Buf, typename OpenDecode, typename CloseDecode, typename OpenPrompt, typename ClosePrompt>
RingPairResult open_rings_with_cells(
    DriveCells& cells,
    std::vector<Buf>& decode_bufs,
    size_t decode_without,
    std::vector<Buf>& prompt_bufs,
    const std::vector<Buf>& prompt_extra,
    OpenDecode&& open_decode,
    CloseDecode&& close_decode,
    OpenPrompt&& open_prompt,
    ClosePrompt&& close_prompt
) {
    if (!open_decode()) {
        if (!close_decode()) return RingPairResult::PrimaryQuarantined;
        if (decode_bufs.size() <= decode_without) return RingPairResult::PrimaryFailed;
        decode_bufs.erase(decode_bufs.begin() + static_cast<std::ptrdiff_t>(decode_without), decode_bufs.end());
        cells.never_swap();
        if (!open_decode()) {
            return close_decode() ? RingPairResult::PrimaryFailed : RingPairResult::PrimaryQuarantined;
        }
    }
    const size_t prompt_without = add_cells_for_prompts(cells, prompt_bufs, prompt_extra);
    if (open_prompt()) return RingPairResult::Ok;
    if (!close_prompt()) return RingPairResult::SecondaryQuarantined;
    if (prompt_bufs.size() <= prompt_without && decode_bufs.size() <= decode_without) {
        return close_decode() ? RingPairResult::SecondaryFailed : RingPairResult::PrimaryQuarantined;
    }
    // Close the decode ring first so its extra registrations are released before reopening either ring.
    if (!close_decode()) return RingPairResult::PrimaryQuarantined;
    if (decode_bufs.size() > decode_without) {
        decode_bufs.erase(decode_bufs.begin() + static_cast<std::ptrdiff_t>(decode_without), decode_bufs.end());
    }
    if (prompt_bufs.size() > prompt_without) {
        prompt_bufs.erase(prompt_bufs.begin() + static_cast<std::ptrdiff_t>(prompt_without), prompt_bufs.end());
    }
    cells.never_swap();
    if (!open_decode()) {
        return close_decode() ? RingPairResult::PrimaryReopenFailed : RingPairResult::PrimaryQuarantined;
    }
    if (!open_prompt()) {
        if (!close_prompt()) return RingPairResult::SecondaryQuarantined;
        return close_decode() ? RingPairResult::SecondaryFailed : RingPairResult::PrimaryQuarantined;
    }
    return RingPairResult::Ok;
}

// The slots of the stream that reads for prompts alternate between two banks. The last `borrowed` of each bank are positions of
// the ring for misses, those of the second bank behind those of the first. Puts in the cells that they have now.
template <typename Slot>
void renew_stream_slots(const DriveCells& cells, uint32_t own, uint32_t borrowed, std::vector<Slot>& slots) {
    for (uint32_t k = 2u * own; k < slots.size(); ++k) {
        const DriveCell& cell = cells.ring(DriveCells::Ring::Miss, (k % 2u) * borrowed + k / 2u - own);
        slots[k] = {cell.ptr, cell.sweep_buf};
    }
}

enum class WritableFallbackStatus : uint8_t {
    Ok = 0u,
    CleanupFailed,
    MemRefreshFailed,
};

// Releases partially allocated drive-writable slabs after an allocation failure, checking every slab's cleanup result,
// and refreshes available host memory before retrying without DS41_TP1_ROTATE_SLOTS.
// On any cleanup failure, quarantines slabs and stops startup rather than retrying with stale memory figures.
template <typename Slab, typename ReadAvailMib>
WritableFallbackStatus drop_writable_slabs_and_refresh_mem(
    std::vector<Slab>& slabs, uint64_t& avail_mib, ReadAvailMib&& read_avail_mib
) {
    bool clean = true;
    for (auto& slab : slabs) {
        if (!slab.free()) clean = false;
    }
    if (!clean) {
        for (auto& slab : slabs) slab.quarantine();
        return WritableFallbackStatus::CleanupFailed;
    }
    slabs.clear();
    const uint64_t fresh = read_avail_mib();
    if (fresh == 0ULL) return WritableFallbackStatus::MemRefreshFailed;
    avail_mib = fresh;
    return WritableFallbackStatus::Ok;
}

} // namespace ds41::tp2
