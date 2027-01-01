// tests/test_b1_slab_engram_host.cpp — Exhaustive host tests for:
//   1. B=1 no-fork contiguous DecodeMetaSlab fast-path (bit-for-bit parity
//      against the general builder across M=1..16, SWA wrap & 2:1 parity
//      boundaries, slots 0..127, and sampling/prestage combinations).
//   2. Engram M > 64 compact RoCE gating invariants (M=65..512).
//   3. Opt-in DS41_PINNED_MLOCK env parsing, page alignment, read-only &
//      writable pre-touch, best-effort mlock/munlock, and default no-op.

#include "ds41_decode_attn_swa.hpp"
#include "ds41_engram_draft_prefetch.hpp"
#include "ds41_pinned_mlock.hpp"

#include <algorithm>
#include <cerrno>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <vector>

#if defined(__unix__) || defined(__APPLE__)
#include <sys/mman.h>
#endif

namespace {

int g_checks = 0;
int g_fails  = 0;

#define CHECK(cond, msg)                                                                  \
    do {                                                                                  \
        ++g_checks;                                                                       \
        if (!(cond)) {                                                                    \
            ++g_fails;                                                                    \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, (msg));          \
        }                                                                                 \
    } while (0)

// Verbatim host reference matching the general DecodeMetaSlab builder in
// `src/runtime/29_decode_forward.cuh` (including `kMaxSlots` scan in
// `fill_tap_dst`, nested O(M^2) `fill_comp_pairs`, and `fill_win_prev_small`).
void build_general_decode_meta_ref(
    ds41::p17g::DecodeMetaSlab* h_slab,
    const int32_t* slot_ids,
    const int32_t* positions,
    const int32_t* token_ids,
    int M,
    int max_slots,
    bool want_prestage_decode,
    bool do_head,
    bool skip_target_sample_eff,
    const ds41::p17g::SampleSeedTemp* sample_params,
    uint64_t run_key,
    ds41::cold_shield::Rows shield
) {
    const size_t meta_i32_bytes = static_cast<size_t>(M) * sizeof(int32_t);
    std::memcpy(h_slab->slot_ids, slot_ids, meta_i32_bytes);
    std::memcpy(h_slab->positions, positions, meta_i32_bytes);
    if (token_ids) {
        std::memcpy(h_slab->token_ids, token_ids, meta_i32_bytes);
    }

    // fill_tap_dst
    int32_t slot_max_pos[ds41::kMaxSlots];
    int32_t slot_max_row[ds41::kMaxSlots];
    for (int s = 0; s < max_slots; ++s) {
        slot_max_pos[s] = -1;
        slot_max_row[s] = -1;
    }
    std::memset(h_slab->tap_slot_dst, 0xFF, meta_i32_bytes);
    for (int m = 0; m < M; ++m) {
        const int32_t s = slot_ids[m];
        if (positions[m] >= slot_max_pos[s]) {
            slot_max_pos[s] = positions[m];
            slot_max_row[s] = m;
        }
    }
    for (int s = 0; s < max_slots; ++s) {
        if (slot_max_row[s] >= 0) {
            h_slab->tap_slot_dst[slot_max_row[s]] = s;
        }
    }

    h_slab->cold_shield = shield;
    h_slab->run_key     = run_key;

    if (want_prestage_decode) {
        // fill_comp_pairs (general O(M^2) scan)
        for (int m = 0; m < M; ++m) {
            h_slab->comp_pair_even[m] = -1;
            h_slab->comp_save_even[m] = ((positions[m] & 1) == 0) ? 1 : 0;
        }
        for (int m = 0; m < M; ++m) {
            if ((positions[m] & 1) == 1) {
                const int32_t ts = slot_ids[m];
                const int32_t tp = positions[m] - 1;
                for (int j = 0; j < M; ++j) {
                    if (slot_ids[j] == ts && positions[j] == tp) {
                        h_slab->comp_pair_even[m] = j;
                        h_slab->comp_save_even[j] = 0;
                        break;
                    }
                }
            }
        }
        if (do_head && !skip_target_sample_eff) {
            for (int m = 0; m < M; ++m) {
                h_slab->sample_pos[m]   = static_cast<uint64_t>(positions[m]);
                h_slab->sample_seeds[m] = sample_params ? sample_params[m].seed : 0ULL;
                h_slab->sample_temps[m] = sample_params ? sample_params[m].temperature : 0.0f;
            }
        }
    }

    h_slab->fork_meta.num_forks = 0;

    // fill_win_prev_small (general O(M^2) scan)
    const size_t win_elems = static_cast<size_t>(M) * ds41::kSwaWindow;
    std::memset(h_slab->batch_win_prev, 0xFF, win_elems * sizeof(int32_t));
    for (int m = 0; m < M; ++m) {
        const int32_t sm = slot_ids[m];
        const int32_t pm = positions[m];
        const int32_t win_start = std::max(0, pm - ds41::kSwaWindow + 1);
        int32_t* dst_row = h_slab->batch_win_prev + static_cast<size_t>(m) * ds41::kSwaWindow;
        for (int j = 0; j < M; ++j) {
            if (slot_ids[j] == sm) {
                const int32_t pj = positions[j];
                if (pj >= win_start && pj <= pm) {
                    dst_row[pj - win_start] = j;
                }
            }
        }
    }
}

void test_b1_contiguous_eligibility() {
    int32_t slots[20];
    int32_t pos[20];
    for (int i = 0; i < 20; ++i) {
        slots[i] = 7;
        pos[i] = 100 + i;
    }

    // Valid M=1..16
    for (int M = 1; M <= ds41::p17g::kB1ContiguousFastMaxM; ++M) {
        CHECK(ds41::p17g::is_b1_contiguous_decode_meta_eligible(slots, pos, M, false, false),
              "valid B=1 contiguous M=1..16 must be eligible");
    }

    // Rejects M=0, M=17, null pointers
    CHECK(!ds41::p17g::is_b1_contiguous_decode_meta_eligible(slots, pos, 0, false, false), "M=0 rejected");
    CHECK(!ds41::p17g::is_b1_contiguous_decode_meta_eligible(slots, pos, 17, false, false), "M=17 rejected");
    CHECK(!ds41::p17g::is_b1_contiguous_decode_meta_eligible(nullptr, pos, 4, false, false), "null slots rejected");
    CHECK(!ds41::p17g::is_b1_contiguous_decode_meta_eligible(slots, nullptr, 4, false, false), "null pos rejected");

    // Rejects forks and COW
    CHECK(!ds41::p17g::is_b1_contiguous_decode_meta_eligible(slots, pos, 6, true, false), "fork rejected");
    CHECK(!ds41::p17g::is_b1_contiguous_decode_meta_eligible(slots, pos, 6, false, true), "cow rejected");

    // Rejects negative slot / pos and int32 overflow
    int32_t neg_s[2] = {-1, -1};
    int32_t neg_p[2] = {-1, 0};
    int32_t ovf_p[4] = {INT32_MAX - 2, INT32_MAX - 1, INT32_MAX, INT32_MIN};
    CHECK(!ds41::p17g::is_b1_contiguous_decode_meta_eligible(neg_s, pos, 1, false, false), "neg slot rejected");
    CHECK(!ds41::p17g::is_b1_contiguous_decode_meta_eligible(slots, neg_p, 1, false, false), "neg pos rejected");
    CHECK(!ds41::p17g::is_b1_contiguous_decode_meta_eligible(slots, ovf_p, 4, false, false), "pos overflow rejected");

    // Rejects multi-slot and non-contiguous positions
    slots[3] = 8;
    CHECK(!ds41::p17g::is_b1_contiguous_decode_meta_eligible(slots, pos, 4, false, false), "multi-slot rejected");
    slots[3] = 7;

    pos[2] = 103; // gap
    CHECK(!ds41::p17g::is_b1_contiguous_decode_meta_eligible(slots, pos, 4, false, false), "gap pos rejected");
    pos[2] = 101; // duplicate
    CHECK(!ds41::p17g::is_b1_contiguous_decode_meta_eligible(slots, pos, 4, false, false), "dup pos rejected");
    pos[2] = 99;  // decreasing
    CHECK(!ds41::p17g::is_b1_contiguous_decode_meta_eligible(slots, pos, 4, false, false), "decreasing pos rejected");
}

void test_b1_contiguous_bit_exact_parity() {
    const int32_t kPositions[] = {0, 1, 2, 126, 127, 128, 129, 255, 256, 4095, 4096, 65535};
    const int32_t kSlots[]     = {0, 1, 63, 64, 127};

    // Heap-allocate slabs (each is ~107 KiB).
    auto slab_fast = std::make_unique<ds41::p17g::DecodeMetaSlab>();
    auto slab_ref  = std::make_unique<ds41::p17g::DecodeMetaSlab>();

    int32_t slot_ids[16];
    int32_t positions[16];
    int32_t token_ids[16];
    ds41::p17g::SampleSeedTemp sparams[16];

    for (int32_t s0 : kSlots) {
        for (int32_t p0 : kPositions) {
            for (int M = 1; M <= ds41::p17g::kB1ContiguousFastMaxM; ++M) {
                for (int m = 0; m < M; ++m) {
                    slot_ids[m]  = s0;
                    positions[m] = p0 + m;
                    token_ids[m] = 1000 + s0 * 17 + m * 31;
                    sparams[m].seed = 0x9E3779B97F4A7C15ULL ^ static_cast<uint64_t>(p0 + m) * 0x100000001B3ULL;
                    sparams[m].temperature = (m & 1) ? 0.85f : 0.0f;
                }

                // Exercise 4 flag combinations per (slot, pos0, M)
                for (int mode = 0; mode < 4; ++mode) {
                    const bool want_prestage = (mode != 0);
                    const bool do_head       = (mode >= 2);
                    const bool use_toks      = ((mode & 1) == 1);
                    const bool use_sparams   = (mode == 3);
                    const uint64_t run_key   = (mode >= 2) ? (0xCAFEBABE00000000ULL | static_cast<uint64_t>(p0)) : 0ULL;
                    ds41::cold_shield::Rows shield{};
                    if (mode == 3) {
                        shield.rows = M;
                        shield.live = M;
                    }

                    // Poison both slabs identically so any missing/extra write shows up in full-slab memcmp!
                    std::memset(slab_fast.get(), 0xA5, sizeof(ds41::p17g::DecodeMetaSlab));
                    std::memset(slab_ref.get(),  0xA5, sizeof(ds41::p17g::DecodeMetaSlab));

                    CHECK(ds41::p17g::is_b1_contiguous_decode_meta_eligible(slot_ids, positions, M, false, false),
                          "eligible");

                    ds41::p17g::B1ContiguousMetaInput in{};
                    in.slot_id            = s0;
                    in.pos0               = p0;
                    in.M                  = M;
                    in.token_ids          = use_toks ? token_ids : nullptr;
                    in.fill_comp_pairs    = want_prestage;
                    in.fill_sample_params = do_head;
                    in.run_key            = run_key;
                    in.cold_shield        = shield;

                    const bool built = ds41::p17g::build_b1_contiguous_decode_meta(
                        slab_fast.get(), in, use_sparams ? sparams : nullptr);
                    CHECK(built, "build_b1_contiguous_decode_meta returned true");

                    build_general_decode_meta_ref(
                        slab_ref.get(), slot_ids, positions, use_toks ? token_ids : nullptr,
                        M, ds41::kMaxSlots, want_prestage, do_head, /*skip_target_sample_eff=*/false,
                        use_sparams ? sparams : nullptr, run_key, shield);

                    // Full-slab byte-for-byte equality across ALL fields AND untouched tail sentinel bytes!
                    const size_t copy_bytes = ds41::p17g::decode_meta_slab_copy_bytes(M, /*include_win_prev=*/true);
                    CHECK(std::memcmp(slab_fast.get(), slab_ref.get(), copy_bytes) == 0,
                          "fast DecodeMetaSlab prefix bytes must match general builder bit-for-bit");
                    CHECK(std::memcmp(slab_fast.get(), slab_ref.get(), sizeof(ds41::p17g::DecodeMetaSlab)) == 0,
                          "entire DecodeMetaSlab (including untouched tail) must match bit-for-bit");
                }
            }
        }
    }

    // Also verify CSA2 query-group packing at M=9..16 (single slot -> 1 group per tile).
    for (int M = 9; M <= ds41::p17g::kB1ContiguousFastMaxM; ++M) {
        for (int m = 0; m < M; ++m) slot_ids[m] = 64;
        ds41::runtime::LctxQueryGroups g_fast[ds41::runtime::kLctxMaxTiles]{};
        ds41::runtime::LctxQueryGroups g_ref[ds41::runtime::kLctxMaxTiles]{};
        const int t_fast = ds41::runtime::pack_lctx_query_groups(slot_ids, M, 16, g_fast, ds41::runtime::kLctxMaxTiles);
        const int t_ref  = ds41::runtime::pack_lctx_query_groups(slot_ids, M, 16, g_ref,  ds41::runtime::kLctxMaxTiles);
        CHECK(t_fast == t_ref && t_fast == 1, "single-slot M=9..16 packs into 1 CSA2 tile");
        CHECK(std::memcmp(g_fast, g_ref, sizeof(g_fast)) == 0, "CSA2 query groups match bit-for-bit");
    }
}

void test_engram_m_gt_64_gating() {
    // Default TP4 sp_min_m = 640: compact 268 B RoCE + GPU dequant + async RoCE
    // remain active across M = 65..512 (covering C=64 M=192 and Wide-Verify M=512).
    const int kActiveM[] = {1, 16, 64, 65, 96, 128, 192, 256, 384, 512, 639};
    for (int m : kActiveM) {
        CHECK(ds41::engram_dpf::can_use_compact_roce_m(m, 640),
              "compact RoCE must remain eligible for M < sp_min_m (640)");
    }
    CHECK(!ds41::engram_dpf::can_use_compact_roce_m(0, 640), "M=0 ineligible");
    CHECK(!ds41::engram_dpf::can_use_compact_roce_m(640, 640), "M==sp_min_m switches to sparse A2A");
    CHECK(!ds41::engram_dpf::can_use_compact_roce_m(1025, 2048), "M > kCompactRoceMaxM ineligible");
}

void test_pinned_mlock_helper() {
    // 1. Env string parser
    bool valid = false;
    CHECK(!ds41::pinned_mlock::parse_pinned_mlock_str(nullptr, &valid) && valid, "nullptr -> false");
    CHECK(!ds41::pinned_mlock::parse_pinned_mlock_str("", &valid) && valid, "empty -> false");
    CHECK(!ds41::pinned_mlock::parse_pinned_mlock_str("   ", &valid) && valid, "spaces -> false");
    CHECK(!ds41::pinned_mlock::parse_pinned_mlock_str("0", &valid) && valid, "0 -> false");
    CHECK(!ds41::pinned_mlock::parse_pinned_mlock_str("off", &valid) && valid, "off -> false");
    CHECK(!ds41::pinned_mlock::parse_pinned_mlock_str("FALSE", &valid) && valid, "FALSE -> false");
    CHECK(!ds41::pinned_mlock::parse_pinned_mlock_str("no", &valid) && valid, "no -> false");

    CHECK(ds41::pinned_mlock::parse_pinned_mlock_str("1", &valid) && valid, "1 -> true");
    CHECK(ds41::pinned_mlock::parse_pinned_mlock_str(" 1 ", &valid) && valid, "trimmed 1 -> true");
    CHECK(ds41::pinned_mlock::parse_pinned_mlock_str("true", &valid) && valid, "true -> true");
    CHECK(ds41::pinned_mlock::parse_pinned_mlock_str("ON", &valid) && valid, "ON -> true");
    CHECK(ds41::pinned_mlock::parse_pinned_mlock_str("Yes", &valid) && valid, "Yes -> true");

    CHECK(!ds41::pinned_mlock::parse_pinned_mlock_str("2", &valid) && !valid, "2 -> invalid false");
    CHECK(!ds41::pinned_mlock::parse_pinned_mlock_str("-1", &valid) && !valid, "-1 -> invalid false");
    CHECK(!ds41::pinned_mlock::parse_pinned_mlock_str("1x", &valid) && !valid, "1x -> invalid false");

    // 2. Default env (unset) must be OFF and no-op
    ::unsetenv("DS41_PINNED_MLOCK");
    CHECK(!ds41::pinned_mlock::pinned_mlock_enabled_from_env(), "default DS41_PINNED_MLOCK is false");

    // 3. Page alignment helper
    void* aligned_p = nullptr;
    size_t aligned_n = 0u;
    CHECK(!ds41::pinned_mlock::align_range_to_pages(nullptr, 4096u, 4096u, &aligned_p, &aligned_n),
          "null ptr rejected");
    CHECK(!ds41::pinned_mlock::align_range_to_pages(reinterpret_cast<void*>(0x1000u), 0u, 4096u, &aligned_p, &aligned_n),
          "zero bytes rejected");
    CHECK(!ds41::pinned_mlock::align_range_to_pages(reinterpret_cast<void*>(0x1000u), 4096u, 3000u, &aligned_p, &aligned_n),
          "non-pow2 page size rejected");
    CHECK(ds41::pinned_mlock::align_range_to_pages(reinterpret_cast<void*>(0x1007u), 100u, 4096u, &aligned_p, &aligned_n),
          "sub-page range aligns");
    CHECK(aligned_p == reinterpret_cast<void*>(0x1000u) && aligned_n == 4096u, "sub-page aligns to 1 page");
    CHECK(ds41::pinned_mlock::align_range_to_pages(reinterpret_cast<void*>(0x1FF0u), 32u, 4096u, &aligned_p, &aligned_n),
          "straddling range aligns");
    CHECK(aligned_p == reinterpret_cast<void*>(0x1000u) && aligned_n == 8192u, "straddling range aligns to 2 pages");

    // 4. Writable buffer pre-touch + best-effort mlock + munlock
    const size_t ps = ds41::pinned_mlock::os_page_size_bytes();
    CHECK(ps >= 4096u && (ps & (ps - 1u)) == 0u, "OS page size is power of two >= 4096");
    const size_t buf_bytes = ps * 4u;
    void* buf = nullptr;
    CHECK(::posix_memalign(&buf, ps, buf_bytes) == 0 && buf != nullptr, "posix_memalign 4 pages");
    if (buf) {
        auto* bytes = static_cast<uint8_t*>(buf);
        for (size_t i = 0u; i < buf_bytes; ++i) {
            bytes[i] = static_cast<uint8_t>((i * 131u + 17u) & 0xFFu);
        }

        // Default disabled path must be a strict no-op (zero syscalls)
        const auto noop_res = ds41::pinned_mlock::maybe_mlock_before_register(buf, buf_bytes, "noop_test", false);
        CHECK(!noop_res.attempted && !noop_res.locked && noop_res.err_no == 0, "default OFF is no-op");

        // Direct best-effort mlock must either succeed or fail gracefully with ENOMEM/EPERM without corrupting bytes
        const auto res = ds41::pinned_mlock::best_effort_mlock_range(
            buf, buf_bytes, "unit_rw", /*pre_touch=*/true, /*read_only=*/false, /*log_failure=*/false);
        CHECK(res.attempted && res.aligned_bytes == buf_bytes, "best_effort_mlock attempted full aligned range");
        CHECK(res.locked || res.err_no == ENOMEM || res.err_no == EPERM || res.err_no == EAGAIN,
              "best_effort_mlock succeeded or returned graceful OS errno");
        for (size_t i = 0u; i < buf_bytes; ++i) {
            if (bytes[i] != static_cast<uint8_t>((i * 131u + 17u) & 0xFFu)) {
                CHECK(false, "pretouch + mlock corrupted writable buffer");
                break;
            }
        }
        if (res.locked) {
            ds41::pinned_mlock::best_effort_munlock_range(buf, buf_bytes);
        }
        std::free(buf);
    }

    // 5. Read-only mapping pre-touch + mlock (must NEVER write / SIGSEGV!)
#if defined(__unix__) || defined(__APPLE__)
    void* ro_map = ::mmap(nullptr, buf_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    CHECK(ro_map != MAP_FAILED && ro_map != nullptr, "mmap 4 pages for read-only mlock test");
    if (ro_map != MAP_FAILED && ro_map != nullptr) {
        auto* ro_bytes = static_cast<uint8_t*>(ro_map);
        for (size_t i = 0u; i < buf_bytes; ++i) ro_bytes[i] = static_cast<uint8_t>(i ^ 0x5Au);
        CHECK(::mprotect(ro_map, buf_bytes, PROT_READ) == 0, "mprotect PROT_READ");
        const auto ro_res = ds41::pinned_mlock::best_effort_mlock_range(
            ro_map, buf_bytes, "unit_ro", /*pre_touch=*/true, /*read_only=*/true, /*log_failure=*/false);
        CHECK(ro_res.attempted && ro_res.aligned_bytes == buf_bytes, "read-only mlock attempted safely");
        if (ro_res.locked) {
            ds41::pinned_mlock::best_effort_munlock_range(ro_map, buf_bytes);
        }
        ::munmap(ro_map, buf_bytes);
    }
#endif

    // 6. Null / zero-length no-ops
    const auto null_res = ds41::pinned_mlock::best_effort_mlock_range(nullptr, 4096u, "null", true, false, false);
    CHECK(!null_res.attempted && !null_res.locked, "null best_effort_mlock is no-op");
    ds41::pinned_mlock::best_effort_munlock_range(nullptr, 4096u);
}

} // namespace

int main() {
    test_b1_contiguous_eligibility();
    test_b1_contiguous_bit_exact_parity();
    test_engram_m_gt_64_gating();
    test_pinned_mlock_helper();

    if (g_fails != 0) {
        std::fprintf(stderr, "FAILED: test_b1_slab_engram_host (%d failures / %d checks)\n", g_fails, g_checks);
        return 1;
    }
    std::printf("PASS: test_b1_slab_engram_host (%d checks)\n", g_checks);
    return 0;
}
