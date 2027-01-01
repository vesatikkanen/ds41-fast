// Host checks of include/ds41_draft_vocab.hpp: the switch, the kept ids, the rows of each shard and the rule that goes
// back to the whole vocabulary. The kernels run in tests/test_draft_vocab_gpu.cu.
#include "ds41_draft_vocab.hpp"
#include "ds41_tp_layout.hpp"
#include "ds41_lmhead_g16_rt.hpp"
#include "ds41_z2b_runtime_bridge.cuh"

#include <cstdio>

namespace dv  = ds41::draft_vocab;
namespace g16 = ds41::lmhead_g16;

#define CHECK(...) do { if (!(__VA_ARGS__)) { \
    std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #__VA_ARGS__); std::exit(1); } } while (0)

namespace {

void test_switch() {
    for (int w = 1; w <= 4; ++w) {
        for (const char* v : {static_cast<const char*>(nullptr), ""}) CHECK(dv::parse_mode(v, w) == dv::Mode::On);
        for (const char* v : {"0", "3", "11", "on", " 1"}) CHECK(dv::parse_mode(v, w) == dv::Mode::Off);
        CHECK(dv::parse_mode("1", w) == dv::Mode::On);
        CHECK(dv::parse_mode("2", w) == dv::Mode::Pick);
    }
    for (int w : {0, 5, 8}) for (const char* v : {static_cast<const char*>(nullptr), "1", "2"}) CHECK(dv::parse_mode(v, w) == dv::Mode::Off);
    for (int p : {0, 63, 64, 127, 128, 1 << 20}) {
        for (uint64_t seed : {uint64_t{0}, uint64_t{7}, ~uint64_t{0}}) {
            CHECK(!dv::in_turn(dv::Mode::Off, p, seed) && dv::in_turn(dv::Mode::On, p, seed));
        }
        const bool even = p / 64 % 2 == 0;
        CHECK(dv::in_turn(dv::Mode::Pick, p, 100) == even && dv::in_turn(dv::Mode::Pick, p, 101) == !even);
        CHECK(dv::in_turn(dv::Mode::Pick, p, 102) && !dv::in_turn(dv::Mode::Pick, p, 103));
    }
}

// Only Form::Plane may give the 4-bit plane of the target another order.
void test_form() {
    using dv::Form;
    using dv::Mode;
    for (int w = 1; w <= 4; ++w) for (const bool g16 : {false, true}) for (const bool bf16 : {false, true}) {
        CHECK(dv::form_of(Mode::Off, w, g16, bf16) == Form::None);
        const Form want = w <= 2 || (w == 3 && g16 && bf16) ? Form::Plane : g16 ? Form::None : Form::Packed;
        // The kernels for the shard of four nodes refuse a plane in another order, so the target could not read it.
        CHECK(want != Form::Plane || ds41::tp::vocab_range(0, w).size() != static_cast<size_t>(g16::kVocabLocal));
        for (const Mode m : {Mode::On, Mode::Pick}) CHECK(dv::form_of(m, w, g16, bf16) == want);
    }
    CHECK(dv::form_of(dv::parse_mode(nullptr, 4), 4, false, false) == Form::Packed); // default on four nodes
    CHECK(dv::form_of(dv::parse_mode(nullptr, 3), 3, false, false) == Form::Packed); // default on three nodes
    CHECK(!dv::PackedTables{}.valid());
    const uint64_t d = 0x123456789ABCDEFULL, on = dv::fold_startup_agreement(d, Mode::On), pick = dv::fold_startup_agreement(d, Mode::Pick);
    // Two ranks with different settings get a message that names it.
    for (int w = 1; w <= 4; ++w) {
        CHECK(dv::startup_settings(w, dv::parse_mode(nullptr, w)) == 0u);
        for (const Mode x : {Mode::Off, Mode::On, Mode::Pick}) for (const Mode y : {Mode::Off, Mode::On, Mode::Pick}) {
            const uint32_t diff = dv::startup_settings(w, x) ^ dv::startup_settings(w, y);
            CHECK((diff == 0u) == (x == y) && (diff & ~ds41::kStartupSettingsValidMask) == 0u);
            if (x != y) CHECK(ds41::format_startup_settings(diff) == "DS41_DRAFT_VOCAB");
        }
    }
    CHECK(dv::fold_startup_agreement(d, Mode::Off) == d && on != d && pick != d && on != pick);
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
    // The copies of the kept rows with three and four nodes: whole CTAs, all kept ids, a third of the rows less.
    for (int world : {3, 4}) for (int r = 0; r < world; ++r) {
        const auto range = ds41::tp::vocab_range(r, world);
        const int first = static_cast<int>(range.first), rows = static_cast<int>(range.size());
        int n = 0, kept = 0, in = 0;
        const auto s = dv::shard_order(first, rows, n, dv::kHeadTile);
        for (int v = 0; v < rows; ++v) kept += dv::kept(first + v);
        CHECK(static_cast<int>(s.size()) == rows && n % dv::kHeadTile == 0 && n >= kept && n < kept + dv::kHeadTile && n < rows * 7 / 10);
        for (int i = 0; i < n; ++i) {
            CHECK(i == 0 || s[static_cast<size_t>(i)] > s[static_cast<size_t>(i) - 1]); // ties go to the smaller id
            in += dv::kept(first + s[static_cast<size_t>(i)]);
        }
        CHECK(in == kept && ds41::p37d::can_launch_packed7(5, n, 5120, false, false));
    }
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

// The tables may not take the memory that the last check of the start wants to see free.
void test_room() {
    const auto room = [](uint64_t avail, uint64_t floor) { return ds41::z2b::ram_budget_allows(avail, dv::kBuildMib, floor, dv::kLaterMib); };
    const uint64_t copies_mib = 290; // four nodes, the largest
    CHECK(dv::kBuildMib >= copies_mib + 400);
    for (const uint64_t floor : {uint64_t{3072}, uint64_t{8192}, uint64_t{20000}}) {
        CHECK(room(floor + 4796, floor) && !room(floor + 4795, floor));
        CHECK(!room(floor + copies_mib, floor) && !room(floor, floor) && !room(floor - 1, floor) && !room(0, floor));
        CHECK(floor + 4796 - dv::kBuildMib >= floor + dv::kLaterMib);
    }
    CHECK(dv::no_room_text(7168, 3072) == "no memory for its tables: 7168 MiB free, it needs 4796 MiB above the 3072 MiB of DS41_MIN_FREE_MIB");
    CHECK(room(25u * 1024, 3072)); // four nodes keep about this much after a start with the defaults
}

} // namespace

int main() {
    test_switch();
    test_form();
    test_ids();
    test_rows();
    test_follow();
    test_room();
    std::printf("draft vocabulary: %d of %d ids, all host checks passed\n", dv::kKeptIds, dv::kIds);
}
