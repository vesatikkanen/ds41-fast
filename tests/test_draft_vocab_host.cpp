// Host checks of include/ds41_draft_vocab.hpp: the switch, the kept ids, the rows of each shard and the rule that goes
// back to the whole vocabulary. The kernels run in tests/test_draft_vocab_gpu.cu.
#include "ds41_draft_vocab.hpp"
#include "ds41_tp_layout.hpp"
#include "ds41_lmhead_g16_rt.hpp"

#include <cstdio>

namespace dv  = ds41::draft_vocab;
namespace g16 = ds41::lmhead_g16;

#define CHECK(...) do { if (!(__VA_ARGS__)) { \
    std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #__VA_ARGS__); std::exit(1); } } while (0)

namespace {

void test_switch() {
    for (int w = 1; w <= 4; ++w) {
        for (const char* v : {static_cast<const char*>(nullptr), ""}) CHECK(dv::parse_mode(v, w) == (w <= 2 ? dv::Mode::On : dv::Mode::Off));
        for (const char* v : {"0", "3", "11", "on", " 1"}) CHECK(dv::parse_mode(v, w) == dv::Mode::Off);
        CHECK(dv::parse_mode("1", w) == (w <= 3 ? dv::Mode::On : dv::Mode::Off));
        CHECK(dv::parse_mode("2", w) == (w <= 3 ? dv::Mode::Pick : dv::Mode::Off));
    }
    for (int p : {0, 63, 64, 127, 128, 1 << 20}) {
        for (uint64_t seed : {uint64_t{0}, uint64_t{7}, ~uint64_t{0}}) {
            CHECK(!dv::in_turn(dv::Mode::Off, p, seed) && dv::in_turn(dv::Mode::On, p, seed));
        }
        const bool even = p / 64 % 2 == 0;
        CHECK(dv::in_turn(dv::Mode::Pick, p, 100) == even && dv::in_turn(dv::Mode::Pick, p, 101) == !even);
        CHECK(dv::in_turn(dv::Mode::Pick, p, 102) && !dv::in_turn(dv::Mode::Pick, p, 103));
    }
}

void test_ids() {
    int n = 0;
    for (int i = 0; i < dv::kIds; ++i) n += dv::kept(i);
    CHECK(n == dv::kKeptIds && n > dv::kIds / 2 && n < dv::kIds * 2 / 3);
    CHECK(dv::kept(0) && dv::kept(1) && dv::kept(2)); // begin, end, padding
    for (int i = 3; i < 97; ++i) CHECK(dv::kept(i));  // printable ASCII comes first in byte-level BPE
    for (int i = 128000; i < dv::kIds; ++i) CHECK(dv::kept(i)); // special tokens
    CHECK(!dv::kept(303) && !dv::kept(320) && dv::kept(428)); // East Asian comma and full stop, and a quotation mark
    CHECK(dv::kept(-1) && dv::kept(dv::kIds) && dv::kept(1 << 30));
}

void test_rows() {
    static_assert(dv::kTile == g16::kTileRows && dv::kIds == g16::kVocabRows1);
    int total = 0;
    for (int world : {1, 2, 3, 4}) {
        for (int r = 0; r < world; ++r) {
            int n = 0;
            const auto range = ds41::tp::vocab_range(r, world);
            const int first = static_cast<int>(range.first), rows = static_cast<int>(range.size());
            const auto s = dv::shard_order(first, rows, n);
            CHECK(static_cast<int>(s.size()) == rows && n > 0 && n % dv::kTile == 0 && n < rows);
            std::vector<uint8_t> seen(static_cast<size_t>(rows));
            int fill = 0;
            for (int i = 0; i < rows; ++i) {
                const int v = s[static_cast<size_t>(i)];
                CHECK(v >= 0 && v < rows && !seen[static_cast<size_t>(v)] && (i == 0 || i == n || v > s[static_cast<size_t>(i) - 1]));
                seen[static_cast<size_t>(v)] = 1;
                if (dv::kept(first + v)) CHECK(i < n);
                else fill += i < n;
            }
            CHECK(fill < dv::kTile);
            total += n - fill;
        }
    }
    CHECK(total == 4 * dv::kKeptIds);
    int n = 1;
    for (const auto& [first, rows] : {std::pair{0, 0}, {0, 12}, {-8, 8}, {8, dv::kIds}, {1 << 30, 8}, {128000, 64}}) { // the last one has nothing to drop
        CHECK(dv::shard_order(first, rows, n).empty() && n == 0);
    }
}

void test_follow() {
    const int32_t latin = 100, other = 303;
    dv::Follow f;
    uint64_t epoch = 7;
    const auto epoch_of = [&](int) { return epoch; };
    CHECK(!f.small_ok(0, 5, 7)); // before reset: whole vocabulary
    f.reset(2);
    CHECK(f.small_ok(0, 0, 7) && f.small_ok(1, 1 << 20, 7) && f.small_ok(1, 0, 0) && !f.small_ok(2, 0, 7) && !f.small_ok(-1, 0, 7));
    const int32_t slots[] = {0, 1, 1}, tokens[] = {latin, other, latin}, pos[] = {999, 1000, 1001};
    f.note(slots, nullptr, pos, 3, epoch_of); // a pass over embeddings has no tokens
    CHECK(f.small_ok(1, 1000, 7));
    f.note(slots, tokens, pos, 3, epoch_of);
    CHECK(f.small_ok(0, 1000, 7) && !f.small_ok(1, 1000, 7) && !f.small_ok(1, 999 + dv::kWindow, 7));
    CHECK(f.small_ok(1, 1000 + dv::kWindow, 7));
    CHECK(!f.small_ok(1, 996, 7));                // rows ahead of the anchor were rejected drafts
    CHECK(f.small_ok(1, 1000 - dv::kWindow, 7));
    CHECK(f.small_ok(1, 1000, 8));                // the next request in the slot
    const int32_t bad[] = {5}, one[] = {other}, p[] = {7};
    f.note(bad, one, p, 1, epoch_of); // a slot out of range is ignored
    CHECK(f.small_ok(0, 7, 7));
    f.reset(2);
    CHECK(f.small_ok(1, 1000, 7));
    // A text from the prefix cache.
    std::vector<int32_t> text(1000, latin);
    text[900] = text[100] = other;
    f.follow(1, text.data(), text.size(), 9);
    CHECK(!f.small_ok(1, 1000, 9) && !f.small_ok(1, 899 + dv::kWindow, 9) && f.small_ok(1, 900 + dv::kWindow, 9) && f.small_ok(1, 1000, 8));
    f.follow(1, text.data(), 100 + static_cast<size_t>(dv::kWindow), 9); // the last token of the window counts
    CHECK(!f.small_ok(1, 99 + dv::kWindow, 9));
    f.follow(1, text.data(), 101 + static_cast<size_t>(dv::kWindow), 9); // shorter text: the token behind its end is forgotten
    CHECK(f.small_ok(1, 100 + dv::kWindow, 9));
    f.follow(1, nullptr, 0, 9);
    f.follow(2, text.data(), text.size(), 9); // a slot out of range is ignored
    CHECK(f.small_ok(1, 0, 9) && f.small_ok(0, 1000, 9));
}

} // namespace

int main() {
    test_switch();
    test_ids();
    test_rows();
    test_follow();
    std::printf("draft vocabulary: %d of %d ids, all host checks passed\n", dv::kKeptIds, dv::kIds);
}
