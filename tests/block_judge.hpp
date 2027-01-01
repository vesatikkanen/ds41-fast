#pragma once
// tests/block_judge.hpp: is a block what the drive should have put there, and if not, whose bytes are these?
//
// Compares 16 bytes at a time. A word that is not the wanted one is looked up in what was written to the block before: by the
// GPU, then perhaps by the CPU. Those words mean that a cache gave back old bytes or wrote them out late. Host and device run
// the same code, so that tests/test_block_judge_host.cpp shows without a GPU that a planted wrong byte is found.

#include <cstddef>
#include <cstdint>

#if defined(__CUDACC__)
#define BLOCK_JUDGE_HD __host__ __device__ inline
#else
#define BLOCK_JUDGE_HD inline
#endif

namespace block_judge {

struct Word {
    uint64_t a, b;
};
static_assert(sizeof(Word) == 16);

BLOCK_JUDGE_HD bool same(const Word& x, const Word& y) { return ((x.a ^ y.a) | (x.b ^ y.b)) == 0; }

// Word i of the pattern `seed`. No two words of a block are equal, so shifted bytes are found too.
BLOCK_JUDGE_HD Word pattern(uint64_t seed, uint64_t i) {
    uint64_t z = seed * 0x9E3779B97F4A7C15ull + i * 0xD1342543DE82EF95ull + 1u;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z ^= z >> 27;
    return {z, z * 0x94D049BB133111EBull + i};
}

// Something that was in the block before: a copy of another block, or a pattern (seed not 0), or nothing.
struct Old {
    const Word* block = nullptr;
    uint64_t    seed  = 0;
    BLOCK_JUDGE_HD bool is(const Word& w, uint64_t i) const { return block ? same(w, block[i]) : seed != 0 && same(w, pattern(seed, i)); }
};

inline constexpr uint32_t kNone = 0xFFFFFFFFu;

struct Tally {
    uint32_t seen  = 0;     // words looked at
    uint32_t bad   = 0;     // not the wanted ones
    uint32_t gpu   = 0;     // of them: what the GPU had written
    uint32_t cpu   = 0;     // of them: what the CPU had written
    uint32_t first = kNone; // number of the first bad one
    unsigned long long xa = 0, xb = 0; // XOR of all bad words with the wanted ones: with one bad word, exactly what is wrong in it
};

// One word.
BLOCK_JUDGE_HD void look(Tally& t, const Word& got, const Word& want, uint32_t i, const Old& gpu, const Old& cpu) {
    ++t.seen;
    if (same(got, want)) return;
    ++t.bad;
    if (gpu.is(got, i)) ++t.gpu;
    else if (cpu.is(got, i)) ++t.cpu;
    if (i < t.first) t.first = i;
    t.xa ^= got.a ^ want.a; t.xb ^= got.b ^ want.b;
}

BLOCK_JUDGE_HD void add(Tally& t, const Tally& o) {
    t.seen += o.seen; t.bad += o.bad; t.gpu += o.gpu; t.cpu += o.cpu;
    if (o.first < t.first) t.first = o.first;
    t.xa ^= o.xa; t.xb ^= o.xb;
}

// What a check should find in one block.
struct Expect {
    uint32_t words   = 0;     // all of them have to be looked at
    uint32_t flipped = kNone; // word with one planted wrong byte
    Word     flip    = {};    // ... and its wrong bits
    bool     skipped = false; // planted: the drive read did not take place, so all is old
    bool     by_cpu  = false; // ... and the CPU was the last one that wrote all of it, not the GPU
    // Words that are equal in the old and in the wanted block: they cannot show a read that did not take place.
    uint32_t alike   = 0;
};

// The bit to turn round in this byte of word i, so that nobody takes the word for an old one: the first from `bit` on.
inline uint8_t plant(const Word& want, uint64_t i, int byte, int bit, const Old& gpu, const Old& cpu) {
    for (int k = 0;; ++k) { // at most two bits do not do
        const uint8_t flip = static_cast<uint8_t>(1u << ((bit + k) % 8));
        const uint64_t f = static_cast<uint64_t>(flip) << (8 * (byte % 8));
        const Word w{want.a ^ (byte < 8 ? f : 0u), want.b ^ (byte < 8 ? 0u : f)};
        if (!gpu.is(w, i) && !cpu.is(w, i)) return flip;
    }
}

// Null if the tally is what was expected, else what is wrong.
inline const char* verdict(const Tally& t, const Expect& e) {
    if (t.seen != e.words) return "not every word was looked at";
    if (e.skipped) return t.bad + e.alike == e.words && (e.by_cpu ? t.cpu : t.gpu) == t.bad ? nullptr : "PLANTED old bytes not found as such";
    if (e.flipped != kNone) return t.bad == 1 && t.first == e.flipped && t.gpu + t.cpu == 0 && t.xa == e.flip.a && t.xb == e.flip.b ? nullptr : "PLANTED wrong byte not found as such";
    if (t.bad == 0) return nullptr;
    if (t.gpu != 0) return "bytes that the GPU wrote before the drive did";
    if (t.cpu != 0) return "bytes that the CPU wrote before the drive did";
    return "wrong bytes";
}

} // namespace block_judge
