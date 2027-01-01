// ============================================================================
// tests/test_dense_one_copy_host.cpp: the large dense matrices in memory once, packed (DS41_DENSE_ONE_COPY)
//   1. The switch, the names, three sinks behind one
//   2. The raw weights during the start: whole matrices and one node's block, the place of each kind in the buffer
//   3. The pointer rule: null outside of the time in which the layer is unpacked, also for what stays raw later
//   4. The order: random passes on two streams, with decode steps and recorded graphs in between, checked with clocks
// ============================================================================

#include "ds41_attn_shard_load.hpp"
#include "ds41_dense_one_copy.hpp"
#include "ds41_host_pretouch.hpp"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace one = ds41::dense_one;
namespace pk  = ds41::pack;

int failures = 0;
#define CHECK(c) do { if (!(c)) { std::fprintf(stderr, "FAIL %s:%d %s\n", __FILE__, __LINE__, #c); ++failures; } } while (0)

pk::TensorEntry entry(const std::string& name, uint64_t rows, uint64_t cols, uint32_t dtype = pk::DTYPE_F8_E4M3) {
    pk::TensorEntry e{};
    std::snprintf(e.name, sizeof(e.name), "%s", name.c_str());
    e.dtype = dtype;
    e.ndim  = 2u;
    e.shape[0] = rows;
    e.shape[1] = cols;
    e.data_nbytes = rows * cols;
    return e;
}

void test_switch_and_names() {
    for (const int world : {1, 2}) {
        CHECK(one::decide(world, true, nullptr).on && one::decide(world, true, "1").on && !one::decide(world, true, "0").on);
        CHECK(!one::decide(world, true, nullptr).note && !one::decide(world, true, "1").note);
        CHECK(!one::decide(world, false, nullptr).on && !one::decide(world, false, nullptr).note);
        CHECK(!one::decide(world, false, "1").on && one::decide(world, false, "1").note);
    }
    CHECK(one::startup_settings(2, false) == ds41::STARTUP_SETTING_DENSE_RAW && one::startup_settings(2, true) == 0u);
    for (const int world : {1, 3, 4}) CHECK(one::startup_settings(world, false) == 0u);
    for (const int world : {0, 3, 4}) {
        CHECK(!one::decide(world, true, nullptr).on && !one::decide(world, true, nullptr).note);
        CHECK(!one::decide(world, true, "1").on && one::decide(world, true, "1").note);
    }

    CHECK(one::id_of("layers.0.attn.wq_b.weight").layer == 0 && one::id_of("layers.0.attn.wq_b.weight").kind == one::kWqB);
    CHECK(one::id_of("layers.39.attn.wo_a.weight").layer == 39 && one::id_of("layers.39.attn.wo_a.weight").kind == one::kWoA);
    CHECK(one::id_of("layers.7.attn.wo_b.weight").kind == one::kWoB);
    CHECK(one::id_of("layers.12.ffn.shared_experts.w2.weight").kind == one::kSharedW2);
    for (const char* other : {"layers.40.attn.wq_b.weight", "layers.x.attn.wq_b.weight", "layers..attn.wq_b.weight", "mtp.0.attn.wq_b.weight",
                              "layers.1.attn.wq_b.scale", "layers.1.attn.indexer.wq_b.weight", "layers.1.ffn.shared_experts.w1.weight",
                              "layers.1.ffn.experts.3.w2.weight", "layers.1.attn.wq_b.weight.x", "head.weight", ""}) {
        CHECK(!one::id_of(other).valid());
    }
}

void test_cpu_lists() {
    const std::string path = "/tmp/ds41_zoneinfo_" + std::to_string(::getpid());
    std::FILE* f = std::fopen(path.c_str(), "w");
    CHECK(f != nullptr);
    if (!f) return;
    std::fprintf(f, "Node 0, zone   Normal\n  pages free     999999\n        high     22026\n  pagesets\n    cpu: 0\n"
                    "              count:    512\n              high:     62\n              high_min: 62\n    cpu: 1\n              count:    1024\n");
    (void)std::fclose(f);
    CHECK(one::cpu_list_mib(path.c_str()) == 1536u * static_cast<uint64_t>(::sysconf(_SC_PAGESIZE)) >> 20);
    (void)::unlink(path.c_str());
    CHECK(one::cpu_list_mib(path.c_str()) == 0u);
    // 4930 MiB freed, 4533 taken: MemAvailable should show 397 more. It shows 300 less, so 697 are missing in it.
    one::Unseen u;
    u.lists = 500u;
    u.packed(100000u, 4930u, 4533u, 99700u, 1557u);
    CHECK(u.now(99700u, 1557u) == 697u);
    CHECK(u.now(100300u, 1557u) == 97u);  // the lists get shorter, and MemAvailable shows more
    CHECK(u.now(100397u, 1557u) == 0u);   // it shows everything, others have filled the lists again
    CHECK(u.now(99000u, 1557u) == 697u);  // others have taken memory since
    CHECK(u.now(99700u, 600u) == 100u && u.now(99700u, 400u) == 0u && u.now(0u, 1557u) == 0u);
    u.packed(100000u, 4930u, 4533u, 99700u, 628u); // most of what is missing is not in the lists
    CHECK(u.now(99700u, 1557u) == 128u);
    u.packed(0u, 4930u, 4533u, 100u, 1557u);
    CHECK(u.now(1u, 1557u) == 0u);
}

struct FakeSink final : pk::ExternalTensorSink {
    std::string only;
    uint64_t    got = 0u;
    bool wants(const pk::TensorEntry& e) const noexcept override { return only == e.name; }
    bool absorb(const pk::TensorEntry&, uint64_t, const uint8_t*, size_t n) override { got += n; return true; }
};

void test_three_sinks() {
    FakeSink embed, draft;
    embed.only = "embed.weight";
    draft.only = "mtp.0.ffn.experts.0.w1.weight";
    auto store = std::make_unique<one::HostStore>();
    pk::ExternalTensorSinks all;
    CHECK(all.empty());
    all.add(&embed);
    all.add(&draft);
    all.add(store.get());
    CHECK(!all.empty());
    const std::vector<uint8_t> bytes(64u * 64u, 7u);
    for (const std::string& name : {embed.only, draft.only, std::string("layers.3.attn.wo_a.weight")}) {
        const auto e = entry(name, 64u, 64u);
        CHECK(all.wants(e) && all.absorb(e, 0u, bytes.data(), bytes.size()));
    }
    CHECK(!all.wants(entry("layers.3.attn.wkv.weight", 64u, 64u)) && !all.absorb(entry("x", 64u, 64u), 0u, bytes.data(), 1u));
    CHECK(embed.got == bytes.size() && draft.got == bytes.size() && store->find(3, one::kWoA));
    CHECK(!store->wants(entry("layers.3.attn.wo_a.weight", 64u, 64u, pk::DTYPE_BF16)));
}

// Sends a matrix in pieces, as the loader does, and compares what the store keeps with the block.
void send(one::HostStore& s, const pk::TensorEntry& e, const pk::TensorBlock& want, std::mt19937& rng) {
    std::vector<uint8_t> full(e.data_nbytes);
    for (auto& b : full) b = static_cast<uint8_t>(rng());
    const auto id = one::id_of(e);
    for (uint64_t at = 0u; at < full.size();) {
        CHECK(s.find(id.layer, id.kind) == nullptr || at >= (want.row + want.rows) * e.shape[1] - (e.shape[1] - want.col - want.cols));
        const uint64_t n = std::min<uint64_t>(1u + rng() % (full.size() / 5u), full.size() - at);
        CHECK(s.absorb(e, at, full.data() + at, n));
        at += n;
    }
    const auto* m = s.find(e);
    CHECK(m && m->bytes() == want.rows * want.cols && m->block.row == want.row && m->block.col == want.col);
    if (!m) return;
    bool same = true;
    for (uint64_t r = 0u; r < want.rows; ++r) {
        same = same && std::memcmp(m->raw + r * want.cols, full.data() + (want.row + r) * e.shape[1] + want.col, want.cols) == 0;
    }
    CHECK(same);
}

struct Views { // what the weights of the model hold
    one::WeightPtr weight[ds41::kNumLayers][one::kKinds]{};
    bool           packed[ds41::kNumLayers][one::kKinds]{};
};

void test_store_and_pointers() {
    std::mt19937 rng(20);
    auto s = std::make_unique<one::HostStore>();
    const pk::TensorEntry small[] = {entry("layers.0.attn.wq_b.weight", 256u, 128u), entry("layers.0.attn.wo_a.weight", 64u, 128u),
                                     entry("layers.0.attn.wo_b.weight", 160u, 64u), entry("layers.0.ffn.shared_experts.w2.weight", 32u, 64u),
                                     entry("layers.5.attn.wo_a.weight", 1024u, 128u)};
    uint64_t sum = 0u;
    for (const auto& e : small) {
        send(*s, e, {0u, e.shape[0], 0u, e.shape[1]}, rng);
        sum += e.data_nbytes;
    }
    CHECK(s->raw_bytes() == sum);
    const auto l = one::layout_of(*s); // each kind as large as its largest layer, on 64 KiB
    CHECK(l.at[one::kWqB] == 0u && l.at[one::kWoA] == 65536u && l.at[one::kWoB] == 65536u * 3u && l.at[one::kSharedW2] == 65536u * 4u && l.bytes == 65536u * 5u);
    CHECK(one::layout_of(*std::make_unique<one::HostStore>()).bytes == 0u);

    auto v = std::make_unique<Views>();
    s->connect(0, one::kWqB, {&v->weight[0][one::kWqB], &v->packed[0][one::kWqB]});
    s->connect(5, one::kWoA, {&v->weight[5][one::kWoA], &v->packed[5][one::kWoA]});
    CHECK(!one::is_set(v->weight[0][one::kWqB]) && v->packed[0][one::kWqB]);
    uint8_t buffer[8]{};
    s->point(0, one::kWqB, buffer);
    CHECK(one::is_set(v->weight[0][one::kWqB]) && v->weight[0][one::kWqB] == buffer && !one::is_set(v->weight[5][one::kWoA]));
    s->point(0, one::kWqB, nullptr);
    CHECK(!one::is_set(v->weight[0][one::kWqB]));
    s->free_raw(0, one::kWqB);
    CHECK(s->find(0, one::kWqB) && !s->find(0, one::kWqB)->raw && s->raw_bytes() == sum - small[0].data_nbytes);
    s->stays_raw(5, one::kWoA, buffer);
    CHECK(v->weight[5][one::kWoA] == buffer && !v->packed[5][one::kWoA] && !s->find(5, one::kWoA)->raw);
    s->gone(5, one::kWoA);
    CHECK(!one::is_set(v->weight[5][one::kWoA]) && !v->packed[5][one::kWoA]);
    s->loaded(); // the same matrices are still there
    CHECK(s->find(0, one::kWqB) && s->find(5, one::kWoA));

    // A pack with a part of a layer: the binding skips the layer, so nobody would ever place its matrix.
    {
        auto p = std::make_unique<one::HostStore>();
        CHECK(!p->unconnected().valid());
        const auto stray = entry("layers.5.attn.wo_a.weight", 8192u, 4096u);
        p->absorb(stray, 0u, std::vector<uint8_t>(4096u).data(), 4096u);
        CHECK(p->unconnected().layer == 5 && p->unconnected().kind == one::kWoA); // also not whole
        p->connect(5, one::kWoA, {&v->weight[5][one::kWoA], &v->packed[5][one::kWoA]});
        CHECK(p->unconnected().valid() && !p->find(5, one::kWoA));
    }

    // Two nodes keep their own heads of the decoder layers.
    for (const int rank : {0, 1}) {
        auto t = std::make_unique<one::HostStore>();
        t->configure(&ds41::attn_shard_load::block_of, rank, 2);
        const auto half = static_cast<uint64_t>(rank);
        send(*t, entry("layers.19.attn.wq_b.weight", 32768u, 1280u), {0u, 32768u, 0u, 1280u}, rng);
        send(*t, entry("layers.20.attn.wq_b.weight", 32768u, 1280u), {half * 16384u, 16384u, 0u, 1280u}, rng);
        send(*t, entry("layers.20.attn.wo_a.weight", 8192u, 4096u), {half * 4096u, 4096u, 0u, 4096u}, rng);
        send(*t, entry("layers.20.attn.wo_b.weight", 5120u, 8192u), {0u, 5120u, half * 4096u, 4096u}, rng);
        CHECK(!t->find(19, one::kWqB)->cut && t->find(20, one::kWqB)->cut && t->find(20, one::kWoB)->cut);
    }
}

// Two streams with vector clocks. An unpacking must come after everything that touched the part before, a reader after the
// unpacking of its own layer, and both in every possible run, not only in this one.
struct Model {
    using Clock = std::array<int, 2>;
    Clock now[2]{};
    Clock unpacked{}, read{};              // the two events
    int   layer = -1;                      // what the part holds
    Clock written{};                       // when the unpacking on `writer` was launched
    std::vector<Clock> readers;            // since then
    static Clock join(Clock a, const Clock& b) { return {std::max(a[0], b[0]), std::max(a[1], b[1])}; }
    static bool before(const Clock& a, const Clock& b) { return a[0] <= b[0] && a[1] <= b[1]; }
    void step(int s) { ++now[s][static_cast<size_t>(s)]; }
    void wait(int s, const Clock& e) { now[s] = join(now[s], e); }
    void unpack(int s, int l) {
        step(s);
        CHECK(before(written, now[s]));
        for (const Clock& r : readers) CHECK(before(r, now[s]));
        readers.clear();
        layer   = l;
        written = now[s];
    }
    void use(int s, int l) {
        step(s);
        CHECK(layer == l && before(written, now[s]));
        readers.push_back(now[s]);
    }
};

void test_order() {
    const int tag[2] = {0, 1}; // their addresses stand for the streams
    std::mt19937 rng(2027);
    uint64_t unpacks = 0u, reads = 0u;
    for (int round = 0; round < 4000; ++round) {
        one::BufferOwner o;
        Model            m;
        std::vector<int> graph; // layers that the recorded graph unpacks and reads
        const auto use = [&](int s, int l, bool ahead) {
            const auto t = o.begin(l, &tag[s], false);
            if (t.wait_readers) m.wait(s, m.read);
            if (t.wait_unpack) m.wait(s, m.unpacked);
            if (t.unpack) {
                m.unpack(s, l);
                m.unpacked = m.now[s];
                ++unpacks;
            }
            if (ahead) return; // unpacked early, read by a later call
            m.use(s, l);
            m.read = m.now[s];
            o.end(&tag[s], false);
            ++reads;
        };
        for (int i = 0; i < 60; ++i) {
            const int s = static_cast<int>(rng() % 2u), l = static_cast<int>(rng() % 3u);
            switch (rng() % 8u) {
            case 0: // record a graph: nothing runs, and every layer in it is unpacked by the graph itself
                graph.clear();
                for (int g = 0; g < 2; ++g) {
                    const auto t = o.begin(g, &tag[0], true);
                    CHECK(t.unpack && !t.wait_readers && !t.wait_unpack);
                    o.end(&tag[0], true);
                    graph.push_back(g);
                }
                break;
            case 1: // replay it on the main stream, which the runtime has joined with the side stream
                m.wait(0, m.now[1]);
                for (const int g : graph) {
                    m.unpack(0, g);
                    m.use(0, g);
                }
                if (o.recorded()) o.forget(&tag[0]);
                m.wait(1, m.now[0]); // the next launch on the side stream waits for its input
                break;
            case 2:
                use(s, l, true);
                break;
            default:
                use(s, l, false);
            }
        }
    }
    CHECK(unpacks > 1000u && reads > unpacks);
    one::BufferOwner o; // one layer, many chunks: unpacked once
    int n = 0;
    for (int chunk = 0; chunk < 5; ++chunk) {
        n += o.begin(4, &tag[0], false).unpack;
        o.end(&tag[0], false);
    }
    CHECK(n == 1 && o.held() == 4 && o.begin(5, &tag[0], false).unpack);
    // Layer 5 is unpacked early and unread. Another stream waits for that, whether it reads layer 5 or unpacks another one.
    one::BufferOwner p = o;
    const auto       same = o.begin(5, &tag[1], false), other = p.begin(6, &tag[1], false);
    CHECK(same.wait_unpack && !same.unpack && !same.wait_readers && other.wait_unpack && other.unpack && !other.wait_readers);
}

struct FakeClusterWait {
    std::vector<int64_t> history;
    void set_host_wait_ms(int64_t ms) noexcept { history.push_back(ms); }
};

void test_startup_pack_wait() {
    bool changed = true;
    // Unset / empty => 180 s default, unchanged.
    CHECK(one::startup_pack_wait_sec_from_str(nullptr, &changed) == 180 && !changed);
    CHECK(one::startup_pack_wait_sec_from_str("", &changed) == 180 && !changed);
    CHECK(one::startup_pack_wait_ms_from_str(nullptr) == 180000LL);

    // Valid values inside [5, 600].
    for (const int v : {5, 60, 180, 300, 600}) {
        const std::string s = std::to_string(v);
        CHECK(one::startup_pack_wait_sec_from_str(s.c_str(), &changed) == v && !changed);
        CHECK(one::startup_pack_wait_ms_from_str(s.c_str()) == static_cast<int64_t>(v) * 1000LL);
    }

    // Out-of-range unsigned integers clamp to [5, 600] and report changed=true.
    for (const char* low : {"0", "1", "4"}) {
        CHECK(one::startup_pack_wait_sec_from_str(low, &changed) == 5 && changed);
    }
    for (const char* high : {"601", "9999", "99999999999999999999999999"}) {
        CHECK(one::startup_pack_wait_sec_from_str(high, &changed) == 600 && changed);
    }

    // Malformed strings fall back to default 180 s and report changed=true.
    for (const char* bad : {"-1", "-180", "+60", " 60", "60 ", "180s", "abc", "12.5"}) {
        CHECK(one::startup_pack_wait_sec_from_str(bad, &changed) == 180 && changed);
    }

    // Env lookup helper.
    ::unsetenv(one::kStartupPackWaitEnv);
    CHECK(one::startup_pack_wait_sec_from_env(&changed) == 180 && !changed);
    ::setenv(one::kStartupPackWaitEnv, "240", 1);
    CHECK(one::startup_pack_wait_sec_from_env(&changed) == 240 && !changed);
    CHECK(one::startup_pack_wait_ms_from_env(&changed) == 240000LL && !changed);
    ::setenv(one::kStartupPackWaitEnv, "900", 1);
    CHECK(one::startup_pack_wait_sec_from_env(&changed) == 600 && changed);
    ::unsetenv(one::kStartupPackWaitEnv);

    // RAII guard: normal scope exit restores 0.
    {
        FakeClusterWait c;
        {
            one::ScopedHostWait guard(c, true, 180000LL);
            CHECK(guard.active());
            CHECK(c.history.size() == 1u && c.history[0] == 180000LL);
        }
        CHECK(c.history.size() == 2u && c.history[0] == 180000LL && c.history[1] == 0LL);
    }

    // RAII guard: exception unwind also restores 0.
    {
        FakeClusterWait c;
        bool caught = false;
        try {
            one::ScopedHostWait guard(c, true, 300000LL);
            CHECK(c.history.size() == 1u && c.history[0] == 300000LL);
            throw std::runtime_error("init failed");
        } catch (const std::runtime_error&) {
            caught = true;
        }
        CHECK(caught);
        CHECK(c.history.size() == 2u && c.history[0] == 300000LL && c.history[1] == 0LL);
    }

    // RAII guard: inactive or non-positive wait is a no-op.
    {
        FakeClusterWait c;
        {
            one::ScopedHostWait g1(c, false, 180000LL);
            one::ScopedHostWait g2(c, true, 0LL);
            one::ScopedHostWait g3(c, true, -5LL);
            CHECK(!g1.active() && !g2.active() && !g3.active());
        }
        CHECK(c.history.empty());
    }

    // Source wiring pins (when run from repo root).
    auto slurp = [](const char* path) -> std::string {
        std::ifstream f(path, std::ios::binary);
        return f ? std::string(std::istreambuf_iterator<char>(f), {}) : std::string{};
    };
    const std::string capi = slurp("src/engine/14_c_api.cuh");
    CHECK(!capi.empty());
    CHECK(capi.find("startup_pack_wait_ms_from_env") != std::string::npos);
    CHECK(capi.find("ScopedHostWait pack_wait_guard(eng->cluster, packs, pack_wait_ms);") != std::string::npos);
    const std::string dense_cu = slurp("src/runtime/21b_dense_one_copy.cuh");
    CHECK(!dense_cu.empty());
    CHECK(dense_cu.find("stats.slow_staging_calls") != std::string::npos);
    CHECK(dense_cu.find("stats.max_staging_ms") != std::string::npos);
}

void test_host_pretouch() {
    const size_t ps = ds41::host_pretouch_page_size();
    CHECK(ps >= 4096u && (ps & (ps - 1u)) == 0u);

    // 1. Null and zero-byte edges: never dereference, return 0.
    CHECK(ds41::pretouch_host_pages(nullptr, 0u) == 0u);
    CHECK(ds41::pretouch_host_pages(nullptr, 4096u) == 0u);
    const uint8_t one_byte = 0x5Au;
    CHECK(ds41::pretouch_host_pages(&one_byte, 0u) == 0u);
    CHECK(ds41::pretouch_host_pages(&one_byte, 1u) == 1u);
    CHECK(one_byte == 0x5Au);

    // 2. Exact page-coverage + read-only + zero-OOB proof using hardware MMU guard pages:
    //    [PROT_NONE guard] [4 x PROT_READ data pages] [PROT_NONE guard]
    //    Any write OR any 1-byte read outside [ptr, ptr + bytes) triggers immediate SIGSEGV.
    constexpr size_t kDataPages = 4u;
    const size_t map_bytes = (kDataPages + 2u) * ps;
    void* raw_map = ::mmap(nullptr, map_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    CHECK(raw_map != MAP_FAILED);
    if (raw_map != MAP_FAILED) {
        auto* base = static_cast<uint8_t*>(raw_map) + ps;
        const size_t data_bytes = kDataPages * ps;
        std::vector<uint8_t> expected(data_bytes);
        for (size_t i = 0u; i < data_bytes; ++i) {
            const uint8_t v = static_cast<uint8_t>((i * 131u + 17u) & 0xFFu);
            base[i] = v;
            expected[i] = v;
        }
        CHECK(::mprotect(raw_map, ps, PROT_NONE) == 0);
        CHECK(::mprotect(base + data_bytes, ps, PROT_NONE) == 0);
        CHECK(::mprotect(base, data_bytes, PROT_READ) == 0);

        auto expected_pages = [&](const uint8_t* ptr, size_t len, size_t page) -> size_t {
            if (len == 0u) return 0u;
            const uintptr_t lo = reinterpret_cast<uintptr_t>(ptr);
            const uintptr_t hi = lo + len - 1u;
            return static_cast<size_t>((hi / page) - (lo / page) + 1u);
        };

        // Test aligned, unaligned, exact-page, single-byte, cross-page-boundary, and full-span cases
        // for both actual OS page size and explicit 4096-byte stride.
        for (const size_t stride : {size_t{0u}, size_t{4096u}, ps}) {
            const size_t eff = (stride > 0u) ? stride : ps;
            const size_t offsets[] = {
                0u, 1u, eff - 1u, eff, eff + 1u, data_bytes - 2u, data_bytes - 1u
            };
            const size_t lengths[] = {
                0u, 1u, 2u, 17u, eff - 1u, eff, eff + 1u, 2u * eff, 2u * eff + 13u, data_bytes
            };
            for (const size_t off : offsets) {
                if (off >= data_bytes) continue;
                for (const size_t len : lengths) {
                    if (off + len > data_bytes) continue;
                    const size_t got = ds41::pretouch_host_pages(base + off, len, stride);
                    const size_t want = expected_pages(base + off, len, eff);
                    CHECK(got == want);
                }
            }
            // Exact edge abutting upper PROT_NONE guard page: last 1 byte, last 2 bytes straddling page, full span.
            CHECK(ds41::pretouch_host_pages(base + data_bytes - 1u, 1u, stride) == 1u);
            if (data_bytes >= eff + 1u) {
                CHECK(ds41::pretouch_host_pages(base + eff - 1u, 2u, stride) == 2u);
            }
            CHECK(ds41::pretouch_host_pages(base, data_bytes, stride) == data_bytes / eff);
        }

        // Verify byte-for-byte non-mutation.
        CHECK(std::memcmp(base, expected.data(), data_bytes) == 0);
        CHECK(::munmap(raw_map, map_bytes) == 0);
    }

    // 3. Large anonymous mmap (4 MiB, matching HostStore::absorb allocation pattern).
    const size_t big_bytes = 4u * 1024u * 1024u;
    void* big = ::mmap(nullptr, big_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    CHECK(big != MAP_FAILED);
    if (big != MAP_FAILED) {
        CHECK(ds41::pretouch_host_pages(big, big_bytes) == (big_bytes + ps - 1u) / ps);
        CHECK(::munmap(big, big_bytes) == 0);
    }

    // 4. Source wiring pins across dense staging and pack HtoD paths.
    auto slurp = [](const char* path) -> std::string {
        std::ifstream f(path, std::ios::binary);
        return f ? std::string(std::istreambuf_iterator<char>(f), {}) : std::string{};
    };
    const std::string z2b_bridge = slurp("include/ds41_z2b_runtime_bridge.cuh");
    const std::string dense_cuh  = slurp("include/ds41_dense_one_copy.cuh");
    const std::string z2b_cuda   = slurp("include/ds41_z2b_mxfp8_cuda.cuh");
    const std::string loader     = slurp("src/pack_vmm_loader.cpp");
    const std::string weights    = slurp("src/runtime/20_weights.cuh");
    CHECK(z2b_bridge.find("ds41::pretouch_host_pages(h_raw, wb);") != std::string::npos);
    CHECK(dense_cuh.find("ds41::pretouch_host_pages(m->raw, static_cast<size_t>(m->bytes()));") != std::string::npos);
    CHECK(z2b_cuda.find("ds41::pretouch_host_pages(blob.bytes.data(), blob.bytes.size());") != std::string::npos);
    const size_t loader_p1 = loader.find("ds41::pretouch_host_pages(bptr, to_read);");
    CHECK(loader_p1 != std::string::npos);
    CHECK(loader.find("ds41::pretouch_host_pages(bptr, to_read);", loader_p1 + 1u) != std::string::npos);
    CHECK(weights.find("ds41::pretouch_host_pages(h_w.data(), w_bytes);") != std::string::npos);
}

} // namespace

int main() {
    test_switch_and_names();
    test_cpu_lists();
    test_three_sinks();
    test_store_and_pointers();
    test_order();
    test_startup_pack_wait();
    test_host_pretouch();
    if (failures) {
        std::fprintf(stderr, "test_dense_one_copy_host: %d checks failed\n", failures);
        return 1;
    }
    std::printf("test_dense_one_copy_host: ok\n");
    return 0;
}
