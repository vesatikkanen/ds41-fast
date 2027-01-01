// tests/test_block_judge_host.cpp: does the judge of tests/test_drive_over_gpu_write_gpu.cu find what it has to find?
//
// Runs the judge over blocks in host memory as the kernels do, share by share: a good block, one wrong byte at every byte of a
// word and at the borders of the block, one wrong bit, old bytes of the GPU and of the CPU in one word, one cache line, one
// drive command and the whole block, words left out. The verdict must name each of them, and nothing in a good block.
#include "tests/block_judge.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace bj = block_judge;

static int g_checks = 0;
#define CHECK(x) do { ++g_checks; if (!(x)) { std::fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, #x); std::exit(1); } } while (0)

// As check_kernel does it: every thread its own words, then all together.
static bj::Tally judge(const std::vector<bj::Word>& got, const std::vector<bj::Word>& want, bj::Old gpu, bj::Old cpu, uint32_t threads) {
    bj::Tally all;
    for (uint32_t t = 0; t < threads; ++t) {
        bj::Tally mine;
        for (uint32_t i = t; i < got.size(); i += threads) bj::look(mine, got[i], want[i], i, gpu, cpu);
        bj::add(all, mine);
    }
    return all;
}

int main() {
    const uint32_t n = 3u * 8192u + 768u; // three drive commands of 128 KiB and a rest
    std::mt19937_64 rng(26);
    std::vector<bj::Word> want(n), other(n);
    for (auto& w : want) w = {rng(), rng()};
    for (auto& w : other) w = {rng(), rng()};
    for (uint32_t i = 100; i < 110; ++i) other[i] = want[i]; // alike in both
    const bj::Expect good{n};
    const auto text = [](const char* v) { return std::string(v ? v : ""); };

    for (const uint32_t threads : {1u, 7u, 4096u, 12288u}) {
        const bj::Old gpus[2] = {{other.data(), 0}, {nullptr, 77}};
        for (const bj::Old& gpu : gpus) {
            const bj::Old cpu{nullptr, 99};
            const auto old_gpu = [&](uint32_t i) { return gpu.block ? gpu.block[i] : bj::pattern(gpu.seed, i); };
            auto got = want;
            CHECK(bj::verdict(judge(got, want, gpu, cpu, threads), good) == nullptr);

            // One wrong byte, or one wrong bit: found, with its place, and only when it is there.
            for (const uint32_t at : {0u, 1u, 8191u, 8192u, n - 1u, static_cast<uint32_t>(rng() % n)}) {
                for (int byte = 0; byte < 16; ++byte) {
                    for (const uint8_t flip : {uint8_t{0xFF}, uint8_t{0x01}, uint8_t{0x80}}) {
                        reinterpret_cast<uint8_t*>(&got[at])[byte] ^= flip;
                        const bj::Tally t = judge(got, want, gpu, cpu, threads);
                        CHECK(t.bad == 1 && t.first == at && t.gpu == 0 && t.cpu == 0);
                        CHECK(text(bj::verdict(t, good)) == "wrong bytes");
                        bj::Expect planted{n};
                        planted.flipped = at;
                        CHECK(bj::verdict(t, planted) != nullptr); // something is wrong there, but not what was planted
                        reinterpret_cast<uint8_t*>(&planted.flip)[byte] = flip;
                        CHECK(bj::verdict(t, planted) == nullptr);
                        reinterpret_cast<uint8_t*>(&got[at])[(byte + 5) % 16] ^= 0x10; // one more wrong bit in the same word
                        CHECK(bj::verdict(judge(got, want, gpu, cpu, threads), planted) != nullptr);
                        reinterpret_cast<uint8_t*>(&got[at])[(byte + 5) % 16] ^= 0x10;
                        planted.flipped = at ^ 1u;
                        CHECK(bj::verdict(t, planted) != nullptr); // another place is not the planted one
                        reinterpret_cast<uint8_t*>(&got[at])[byte] ^= flip;
                    }
                }
            }
            bj::Expect planted{n};
            planted.flipped = 5;
            CHECK(bj::verdict(judge(got, want, gpu, cpu, threads), planted) != nullptr); // a plant that nobody sees fails the test

            // Old bytes: 16, one cache line of 128, one drive command, all.
            for (const uint32_t len : {1u, 8u, 8192u}) {
                for (const uint32_t at : {0u, 16384u, n - len}) {
                    for (uint32_t i = at; i < at + len; ++i) got[i] = old_gpu(i);
                    bj::Tally t = judge(got, want, gpu, cpu, threads);
                    CHECK(t.gpu == t.bad && t.bad >= len - std::min(len, 10u) && t.bad > 0 && t.first == at);
                    CHECK(text(bj::verdict(t, good)) == "bytes that the GPU wrote before the drive did");
                    for (uint32_t i = at; i < at + len; ++i) got[i] = bj::pattern(cpu.seed, i);
                    t = judge(got, want, gpu, cpu, threads);
                    CHECK(t.cpu == len && t.gpu == 0 && t.first == at);
                    CHECK(text(bj::verdict(t, good)) == "bytes that the CPU wrote before the drive did");
                    std::copy_n(want.begin() + at, len, got.begin() + at);
                }
            }
            bj::Expect skipped{n};
            skipped.skipped = true;
            skipped.alike   = gpu.block ? 10u : 0u;
            for (uint32_t i = 0; i < n; ++i) got[i] = old_gpu(i);
            CHECK(bj::verdict(judge(got, want, gpu, cpu, threads), skipped) == nullptr);
            CHECK(bj::verdict(judge(got, want, gpu, cpu, threads), good) != nullptr);
            // The CPU wrote all of it last: one word of the GPU is too much, and the other way round.
            for (uint32_t i = 0; i < n; ++i) got[i] = bj::pattern(cpu.seed, i);
            skipped.by_cpu = true;
            skipped.alike  = 0u;
            CHECK(bj::verdict(judge(got, want, gpu, cpu, threads), skipped) == nullptr);
            got[9] = old_gpu(9);
            CHECK(bj::verdict(judge(got, want, gpu, cpu, threads), skipped) != nullptr);
            for (uint32_t i = 0; i < n; ++i) got[i] = old_gpu(i);
            skipped.by_cpu = false;
            skipped.alike  = gpu.block ? 10u : 0u;
            got[9] = bj::pattern(cpu.seed, 9);
            CHECK(bj::verdict(judge(got, want, gpu, cpu, threads), skipped) != nullptr);
            got[9] = old_gpu(9);
            CHECK(bj::verdict(judge(want, want, gpu, cpu, threads), skipped) != nullptr); // the read took place after all
            got[7] = want[7];
            CHECK(bj::verdict(judge(got, want, gpu, cpu, threads), skipped) != nullptr);

            // Blocks shifted by one word.
            std::rotate_copy(want.begin(), want.begin() + 1, want.end(), got.begin());
            CHECK(judge(got, want, gpu, cpu, threads).bad == n);
            // A share that was left out.
            got = want;
            bj::Tally t = judge(got, want, gpu, cpu, threads);
            --t.seen;
            CHECK(bj::verdict(t, good) != nullptr);
        }
    }
    // A planted bit that would give an old word is not taken, whoever wrote that word. It is the bit of the byte that it names.
    for (int byte = 0; byte < 16; ++byte) {
        for (int bit = 0; bit < 8; ++bit) {
            const auto turned = [&](int b) { bj::Word w = want[5]; reinterpret_cast<uint8_t*>(&w)[byte] ^= static_cast<uint8_t>(1u << (b % 8)); return w; };
            std::vector<bj::Word> before(6), later(6);
            before[5] = turned(bit);
            later[5]  = turned(bit + 1);
            const bj::Old no{}, gpu{before.data(), 0}, cpu{later.data(), 0};
            const auto bit_of = [&](const bj::Old& g, const bj::Old& c) { return bj::plant(want[5], 5, byte, bit, g, c); };
            CHECK(bit_of(no, no) == 1u << bit && bit_of(cpu, no) == 1u << bit);
            CHECK(bit_of(gpu, no) == 1u << ((bit + 1) % 8) && bit_of(no, gpu) == bit_of(gpu, no));
            CHECK(bit_of(gpu, cpu) == 1u << ((bit + 2) % 8) && bit_of(cpu, gpu) == bit_of(gpu, cpu));
            bj::Tally t;
            bj::look(t, turned(bit), want[5], 5, gpu, cpu);
            CHECK(t.bad == 1 && t.gpu == 1); // the judge would have called the first choice old bytes
        }
    }
    // Patterns do not repeat within a block and differ between seeds.
    std::vector<uint64_t> a;
    for (uint32_t i = 0; i < n; ++i) { a.push_back(bj::pattern(3, i).a); CHECK(!bj::same(bj::pattern(3, i), bj::pattern(4, i))); }
    std::sort(a.begin(), a.end());
    CHECK(std::adjacent_find(a.begin(), a.end()) == a.end());
    std::printf("block judge: PASS, %d checks\n", g_checks);
    return 0;
}
