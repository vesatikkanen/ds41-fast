// tests/test_page_kinds_host.cpp — which memory page goes where (DS41_PAGE_KINDS, ds41_page_kinds.hpp)
#include "ds41_page_kinds.hpp"

#include <cstdio>
#include <random>

namespace {
int g_fail = 0;
#define CHECK(c)                                                              \
    do {                                                                      \
        if (!(c)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); \
            ++g_fail;                                                         \
        }                                                                     \
    } while (0)

using namespace ds41::page_kinds;
constexpr size_t P = kPageBytes;

void test_switch() {
    const auto is = [](Switch s, bool weights, bool experts, bool speeds) { return s.weights() == weights && s.experts() == experts && s.speeds() == speeds; };
    for (const int world : {1, 2, 3, 4}) {
        CHECK(is(switch_of(nullptr, world), true, true, true));
        CHECK(is(switch_of("0", world), false, false, true) && is(switch_of("", world), false, false, true) && is(switch_of("3", world), false, false, true));
        CHECK(is(switch_of("1", world), true, true, true) && is(switch_of("2", world), true, false, true));
        CHECK(is(switch_of("-1", world), false, false, false));
    }
}

void test_layers_of() {
    CHECK(layers_of(0u, {}).empty());
    CHECK((layers_of(P + 1u, {}) == std::vector<int>{kCold, kCold}));
    // Page 0: 5 bytes of layer 3. Page 1: more of layer 7 than of layer 3. Page 2: all of 7. Page 3: nobody. The last page is no whole one.
    CHECK((layers_of(4u * P + 9u, {{4u * P + 1u, 3u, 39}, {P / 2u, P - 5u, 3}, {P + P / 2u - 5u, 3u * P / 2u + 5u, 7}, {3u * P, P, kCold}}) ==
           std::vector<int>{3, 7, 7, kCold, 39}));
    // Several parts of one layer in one page count together.
    CHECK((layers_of(P, {{0u, 400u, 1}, {400u, 300u, 2}, {700u, 300u, 2}}) == std::vector<int>{2}));
    CHECK((layers_of(P, {{P - 8u, 100u, 5}}) == std::vector<int>{5})); // a span longer than the slab
    // Experts keep their mark. Page 1 has more of the experts of layer 3 than of its weights.
    CHECK((layers_of(4u * P, {{0u, P + 9u, 3}, {P + 9u, 2u * P, 3 + kBlock}, {3u * P + 9u, P, kDraft + kBlock}}) ==
           std::vector<int>{3, 3 + kBlock, 3 + kBlock, kDraft + kBlock}));
    CHECK((layers_of(P, {{0u, P, kDraft + 1}}) == std::vector<int>{kCold}) && (layers_of(P, {{0u, P, kBlock + kDraft + 1}}) == std::vector<int>{kCold}));
}

// Each page goes out once, each layer gets what it asks for, and of one kind if there is enough of it.
void test_piles() {
    std::mt19937 rng(7);
    for (int round = 0; round < 300; ++round) {
        LayerBytes wanted{};
        std::vector<int> asks;
        for (int l = 0; l <= kLayers; ++l) {
            const size_t pages = rng() % 60u;
            wanted[static_cast<size_t>(l)] = pages * P;
            asks.insert(asks.end(), pages, l);
        }
        std::shuffle(asks.begin(), asks.end(), rng);
        const bool     tight = round % 2 == 0; // as many pages as places, else ten times as many
        const unsigned ones = rng() % 101u, unclear = round % 3 == 0 ? rng() % 3u : 0u;
        std::vector<uint8_t> kind(asks.size() * (tight ? 1u : 10u));
        for (auto& k : kind) k = rng() % 100u < unclear ? 0u : rng() % 100u < ones ? 1u : 2u;
        Piles piles(kind, wanted);
        CHECK(piles.border >= 0 && piles.border <= kLayers);
        std::vector<int>                  used(kind.size(), 0);
        std::array<unsigned, kLayers + 1> seen{};
        uint32_t page = 0u;
        for (const int l : asks) {
            CHECK(piles.pick(l, page));
            ++used[page];
            seen[static_cast<size_t>(l)] |= kind[page];
        }
        CHECK(std::all_of(used.begin(), used.end(), [](int u) { return u <= 1; }));
        if (tight) CHECK(!piles.pick(0, page));
        const auto mixed = std::count(seen.begin(), seen.end(), 3u);
        if (!tight && ones > 20u && ones < 80u) CHECK(mixed == 0 && piles.border == kLayers / 2);
    }
    // The draft model stays with one kind, also if both piles are equally high.
    LayerBytes only_draft{};
    only_draft[kDraft] = 50u * P;
    std::vector<uint8_t> kind;
    for (int i = 0; i < 100; ++i) kind.push_back(static_cast<uint8_t>(1 + i % 2));
    Piles    piles(kind, only_draft);
    unsigned seen = 0u;
    uint32_t page = 0u;
    for (int i = 0; i < 50; ++i) {
        CHECK(piles.pick(kDraft, page));
        seen |= kind[page];
    }
    CHECK(seen == 1u);
}

void test_border() {
    LayerBytes same{};
    same.fill(100u);
    CHECK(border_of(same, 4000u, 4000u) == 20);
    CHECK(border_of(same, 2000u, 2000u) == 20);
    CHECK(border_of(same, 2400u, 1600u) == 24);
    CHECK(border_of(same, 9000u, 1000u) == 30);
    CHECK(border_of(same, 1000u, 9000u) == 10);
    CHECK(border_of(same, 4000u, 0u) == kLayers);
    CHECK(border_of(same, 0u, 4000u) == 0);
    CHECK(border_of(same, 0u, 0u) == 0);
    CHECK(border_of(same, 1050u, 1000u) == 10); // too little of both: what kind 1 can fill
}

} // namespace

int main() {
    test_switch();
    test_layers_of();
    test_piles();
    test_border();
    if (g_fail == 0) std::printf("PASS test_page_kinds_host\n");
    return g_fail == 0 ? 0 : 1;
}
