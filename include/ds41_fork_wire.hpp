#pragma once

#include "ds41_c1_decode.hpp"
#include "ds41_kv_layout.hpp"
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace ds41::ctrl {

inline constexpr int32_t kMaxWireForkBranches = c1::TreeBudget::max_forks;
inline constexpr int32_t kMaxWireForkLen      = kv_layout::kMaxForkBranchLen; // 15 (alt_tok + up to 14 cont_tok)
inline constexpr int32_t kMaxWireForkCont     = kMaxWireForkLen - 1;          // 14 continuation tokens on branch 0

// Inline payload shared by prepare, finish and coalesced truncate. All ranks
// must use the same layout. Only branch zero can have continuation rows.
struct WireForkCmd {
    int32_t src_slot = -1;
    int32_t base_pos = -1;
    int32_t num_forks = 0;
    int32_t winner_idx = -1;
    int32_t fork_slot[kMaxWireForkBranches]     = {-1, -1, -1, -1};
    int32_t j_star[kMaxWireForkBranches]        = {-1, -1, -1, -1};
    int32_t sib_batch_row[kMaxWireForkBranches] = {-1, -1, -1, -1};
    int32_t alt_tok[kMaxWireForkBranches]       = {-1, -1, -1, -1};
    int32_t fork_len[kMaxWireForkBranches]      = {1, 1, 1, 1};
    int32_t win_fork_kv_len = 1;
    int32_t cont_tok[kMaxWireForkCont]          = {-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1};
    int32_t pad_p28a = 0;
};
static_assert(std::is_standard_layout_v<WireForkCmd> && std::is_trivially_copyable_v<WireForkCmd>);
static_assert(sizeof(WireForkCmd) == 160 && offsetof(WireForkCmd, win_fork_kv_len) == 96);

} // namespace ds41::ctrl
