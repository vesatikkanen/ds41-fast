#pragma once

// Included inside the P24A kernel namespace and directly by the host fixture.
// No CUDA headers or library declarations inside the runtime's anonymous namespace.
#ifdef __CUDACC__
#define DS41_PP_HD __host__ __device__ __forceinline__
#else
#define DS41_PP_HD inline
#endif

namespace p39e {

// Each half-warp stores four rows of eight floats. Rotate by eight banks
// per row so the four stores occupy disjoint quarters of the 32 banks.
// XOR is its own inverse for the warp-wide float4 readback.
DS41_PP_HD constexpr int out_vec(int row, int vec) noexcept {
    return vec ^ ((row & 3) << 1);
}

// Default split W2 uses two sibling N tiles, short Mode 1 uses four.
// Keep the original division for override widths and partial groups.
DS41_PP_HD constexpr int tile_row(int work, int siblings) noexcept {
    return siblings == 2 ? work >> 1 : siblings == 4 ? work >> 2 :
           siblings == 1 ? work : work / siblings;
}

// Up to eight M tiles of one expert, four columns at a time. Keep the
// expert order for each column so a ticket never waits on a later job.
DS41_PP_HD constexpr void block_w2(int rows, int& moff, int& col) noexcept {
    const int base = moff / 1024 * 1024;
    const int left = (rows - base + 127) / 128;
    const int height = left < 8 ? left : 8;
    const int group = (moff - base) / 128 * 5 + col / 4;
    const int band = height == 8 ? group / 8 : group / height;
    moff = base + (group - band * height) * 128;
    col = band * 4 + col % 4;
}

// Only the shared projection is independent of the TX descriptor. B0 can
// wait for the A tail and B1 for its deferred drains. From band 3 on, a
// reservation recycles a slot from this half and can trail a lag-1 RX.
// Do not change the actual reserve, signal, wait or reduce sequence.
inline constexpr bool stage_before_credit(bool enabled, int band, bool previous_drain,
                                           bool lag1, bool ahead) noexcept {
    return enabled && lag1 && !ahead && (band >= 3 || (previous_drain && band < 2));
}

enum class Addend { none, band, external };

// A may have an external shared projection while B uses the band. Without
// shared work, slot zero is a bitwise copy (adding +0 changes negative zero).
template<bool Fused>
DS41_PP_HD constexpr Addend addend(unsigned slot, bool in_band, bool external,
                                   int limit, int token) noexcept {
    if (Fused || slot != 0u) return Addend::band;
    if (external && (!in_band || token < limit)) return Addend::external;
    return in_band ? Addend::band : Addend::none;
}

// Match the canonical router's initial (-1e30, 1<<29) candidate. Zero
// means ineligible (including NaN), so a winner can be masked in place.
// Equal scores, including opposite signed zeros, share a key.
inline constexpr int missing_expert = 1 << 29;
DS41_PP_HD constexpr unsigned router_key(float score, unsigned bits) noexcept {
    if (!(score >= -1e30f)) return 0u;
    if (score == 0.0f) return 0x80000000u;
    return bits & 0x80000000u ? ~bits : (bits ^ 0x80000000u);
}

DS41_PP_HD constexpr int precedes(int id, int index, int other, int other_index) noexcept {
    return other < id || (other == id && other_index < index);
}

// Coalesced 32-bit activation UE8M0 scale loader (0-ULP identical to per-uint16_t loads,
// neutral 0x7F padding past K_BLKS). Cuts global loads by ~44-50% across every InterWidth:
//   - K_BLKS % 4 == 0 (768->24, 1152->36, 2304->72): 1 uint32_t load per SFW word when 4B-aligned.
//   - K_BLKS % 4 == 2 (576->18, SFW=5): 4 uint32_t + 1 uint16_t (5 loads vs 9) for BOTH
//     even rows (4B-aligned) and odd rows (2B-aligned, reading [p0+2 .. p0+18) with zero OOB).
template <int K_BLKS, int SFW, class LoadU16, class LoadU32, class StoreWord>
DS41_PP_HD void load_sfa_words(
    const unsigned char* p0_a, LoadU16&& load16, LoadU32&& load32, StoreWord&& store
) noexcept {
    static_assert(sizeof(unsigned short) == 2 && sizeof(unsigned int) == 4 &&
                  sizeof(unsigned long long) >= sizeof(const unsigned char*));
    static_assert((K_BLKS & 1) == 0 && K_BLKS >= 2 && SFW == (K_BLKS + 3) / 4);
    const unsigned long long addr = reinterpret_cast<unsigned long long>(p0_a);
    if constexpr ((K_BLKS & 3) == 0) {
        if ((addr & 3ull) == 0ull) {
            #pragma unroll
            for (int ks = 0; ks < SFW; ++ks) {
                store(ks, load32(reinterpret_cast<const unsigned int*>(p0_a + ks * 4)));
            }
            return;
        }
        unsigned int prev = static_cast<unsigned int>(load16(reinterpret_cast<const unsigned short*>(p0_a)));
        #pragma unroll
        for (int ks = 0; ks < SFW - 1; ++ks) {
            const unsigned int u = load32(reinterpret_cast<const unsigned int*>(p0_a + 2 + ks * 4));
            store(ks, prev | (u << 16));
            prev = u >> 16;
        }
        const unsigned int hi = static_cast<unsigned int>(load16(reinterpret_cast<const unsigned short*>(p0_a + K_BLKS - 2)));
        store(SFW - 1, prev | (hi << 16));
    } else {
        if ((addr & 3ull) == 0ull) {
            #pragma unroll
            for (int ks = 0; ks < SFW - 1; ++ks) {
                store(ks, load32(reinterpret_cast<const unsigned int*>(p0_a + ks * 4)));
            }
            const unsigned int lo16 = static_cast<unsigned int>(load16(reinterpret_cast<const unsigned short*>(p0_a + (SFW - 1) * 4)));
            store(SFW - 1, lo16 | 0x7F7F0000u);
        } else {
            unsigned int prev = static_cast<unsigned int>(load16(reinterpret_cast<const unsigned short*>(p0_a)));
            #pragma unroll
            for (int ks = 0; ks < SFW - 1; ++ks) {
                const unsigned int u = load32(reinterpret_cast<const unsigned int*>(p0_a + 2 + ks * 4));
                store(ks, prev | (u << 16));
                prev = u >> 16;
            }
            store(SFW - 1, prev | 0x7F7F0000u);
        }
    }
}

} // namespace p39e

#undef DS41_PP_HD
