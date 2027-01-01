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
    const auto is = [](Switch s, bool weights, bool experts) { return s.weights() == weights && s.experts() == experts; };
    for (const int world : {1, 2, 3, 4}) {
        CHECK(is(switch_of(nullptr, world), true, true) && is(switch_of("", world), true, true));
        CHECK(is(switch_of("0", world), false, false) && is(switch_of("3", world), false, false));
        CHECK(is(switch_of("1", world), true, true) && is(switch_of("2", world), true, false));
        CHECK(is(switch_of("-1", world), false, false));
    }
}

void test_postload() {
    CHECK(postload_mode(nullptr) == 0 && postload_mode("") == 0 && postload_mode("0") == 0);
    CHECK(postload_mode("1") == 1 && postload_mode("2") == 2);
    CHECK(!postload_mode("10") && !postload_mode(" 1") && !postload_mode("-1") && !postload_mode("3"));
    using Order = std::array<size_t, 3>;
    const Order old{0, 1, 2}, changed{0, 2, 1};
    Piles p;
    p.page[0].resize(17);
    for (size_t draft : {1u, 2u}) for (size_t a = 0; a < 9; ++a) for (size_t b = 0; b < 9; ++b) {
        p.draft = draft;
        p.page[1].resize(a);
        p.page[2].resize(b);
        CHECK(return_order(p, 0) == old && return_order(p, 2) == old);
        const auto valid = [&](Order order) {
            if (order != old && order != changed) return false;
            if (!a || !b) return order == old;
            return p.page[order.back()].size() >= b && (order.back() == draft || p.page[draft].size() < b);
        };
        CHECK(valid(return_order(p, 1)));
        CHECK(!valid({1, 2, 0}) && !valid({0, 1, 1})); // unclear first out, or one pile twice
        if (draft == 1 && a && b) CHECK(!valid(a < b ? changed : old));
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

// A machine with kernel 7.0 and driver 580 leaves 1 to 5 % of the pages unclear.
void test_unclear() {
    std::mt19937 rng(11);
    struct Took { bool enough; size_t missing; long mixed; }; // layers with pages of both kinds
    const auto run = [&](size_t kind1, size_t kind2, size_t unclear, size_t places, size_t draft) {
        std::vector<uint8_t> kind(kind1, uint8_t{1});
        kind.insert(kind.end(), kind2, uint8_t{2});
        kind.insert(kind.end(), unclear, uint8_t{0});
        std::shuffle(kind.begin(), kind.end(), rng);
        LayerBytes wanted{};
        for (size_t i = 0; i < places; ++i) wanted[i % kLayers] += P;
        wanted[kDraft] = draft * P;
        Piles  piles(kind, wanted);
        Took   t{piles.enough(wanted), piles.missing(wanted), 0};
        size_t not_its_kind = 0u;
        for (int l = 0; l <= kDraft; ++l) {
            unsigned seen = 0u;
            for (size_t i = wanted[static_cast<size_t>(l)] / P; i-- > 0u;) {
                const bool left = !piles.page[piles.kind_for(l)].empty();
                uint32_t   page = 0u;
                CHECK(piles.pick(l, page) && (kind[page] == piles.kind_for(l) || !left)); // nothing else while its kind is left
                seen |= kind[page];
                not_its_kind += kind[page] != piles.kind_for(l);
            }
            t.mixed += seen == 3u;
        }
        // The count is what happens. Only pages of the other kind that a layer took before their turn come on top.
        CHECK(not_its_kind >= t.missing && (unclear < t.missing || not_its_kind == t.missing));
        return t;
    };
    const auto all_right = [](const Took& t) { return t.enough && t.missing == 0u && t.mixed == 0; };
    // Four nodes: 54,760 pages for about 37,000 places.
    for (const size_t percent : {0u, 2u, 5u, 10u, 30u}) {
        const size_t unclear = 54760u * percent / 100u, kind1 = (54760u - unclear) / 2u;
        CHECK(all_right(run(kind1, 54760u - unclear - kind1, unclear, 36541u, 500u)));
    }
    for (const auto& r : {std::array<size_t, 3>{26705u, 25304u, 2751u}, {28001u, 25240u, 1426u}, {28218u, 25019u, 1604u}, {27842u, 26393u, 608u}})
        CHECK(all_right(run(r[0], r[1], r[2], 36541u, 500u))); // as reported
    // Unequal halves: the border moves. With hardly more pages than places one layer cannot have one kind.
    CHECK(all_right(run(15260u, 8755u, 1585u, 3401u, 0u)) && all_right(run(15260u, 8755u, 1585u, 20480u, 0u)));
    { const Took t = run(15260u, 8755u, 1585u, 24000u, 0u); CHECK(t.enough && t.missing == 245u && t.missing * 50u <= 24000u); } // 480 may be missing
    CHECK(all_right(run(36000u, 300u, 2000u, 33000u, 0u))); // too few of one kind: all get the other
    // Enough pages of both kinds together, but not of each where it is needed.
    { const Took t = run(1999u, 2001u, 200u, 4000u, 0u); CHECK(!t.enough && t.missing == 99u); }
    { const Took t = run(2100u, 2100u, 200u, 4000u, 200u); CHECK(!t.enough && t.missing == 100u); } // the draft model has one kind, too
    { const Took t = run(2116u, 2100u, 200u, 4000u, 200u); CHECK(t.enough && t.missing == 84u); }   // 2 % of 4,200
    { const Took t = run(2115u, 2100u, 200u, 4000u, 200u); CHECK(!t.enough && t.missing == 85u); }
    // As many places as pages: 2 % may be unclear, as before.
    CHECK(run(4900u, 4900u, 200u, 10000u, 0u).enough && !run(4899u, 4900u, 201u, 10000u, 0u).enough);
    CHECK(!run(3500u, 3500u, 3000u, 10000u, 0u).enough && !run(3500u, 3500u, 3000u, 7200u, 0u).enough && run(3500u, 3500u, 3000u, 7000u, 0u).enough);
    // Whatever was sorted before, with up to 2 % of all pages unclear, still is.
    for (int i = 0; i < 300; ++i) {
        const size_t pages = 1000u + rng() % 4000u, unclear = rng() % (pages / 50u + 1u), kind1 = rng() % (pages - unclear + 1u), draft = rng() % 200u;
        CHECK(run(kind1, pages - unclear - kind1, unclear, rng() % (pages - draft + 1u), draft).enough);
    }
}

} // namespace

int main() {
    test_unclear();
    test_switch();
    test_postload();
    test_layers_of();
    test_piles();
    test_border();
    if (g_fail == 0) std::printf("PASS test_page_kinds_host\n");
    return g_fail == 0 ? 0 : 1;
}
