// tests/bench_memory_order_gpu.cu: does cudaMalloc hand out memory in the order in which it was given back? One GB10.
//
// Allocates like the server, one cudaMalloc after the other, and finds the kind of every page and the speed of every large
// allocation. --sort: sorts the free memory first, in the same process (include/ds41_sort_memory.cuh), as a server would.
// each: the pages stay held and every allocation of 512 MiB or more comes from SortedMemory::malloc, with --extra pages on top. ab, ba, turns: all of it is
// given back in this order, then allocated.
// Without it: what the processes before have left, for example tools/ds41_sort_memory.
//
//   bench_memory_order_gpu [--before MiB] [--between "wait:1000,read:20,pin:2,touch:2" --files DIR] [--again "..."] [--slabs "1x9000,9x1830+4+1,..."] [--sort ab|ba|turns|each] [--leave GiB] [--extra pages] [--settle ms] [--seed N] [--csv file]
//
// --slabs in MiB: 1 times 9000, then ... 9 times the group 1830, 4 and 1 and so on. The default is made up after a server on one
// Spark: weights, draft experts, scratch, held pages, then one slab of experts a layer (106 to 216 slots), all with cudaMalloc.
// The small allocations in between are not in the server, they are there to see what they do. Leaves --leave GiB (6).
// --before: MiB that are allocated before the sorting, like the weights of a server. Not looked at.
// --between: what a server may do between the sorting and its large allocations, one after the other. wait: ms. read: GiB of the
// files in DIR through the file cache. --again: the same actions at the end, the speed is measured once more after each. pin: GiB of pinned host memory, touch: GiB of plain host memory, both kept until the end.
// Exit code: 0 measured, 1 not measured or cannot tell the kinds, 2 error, 3 one kind everywhere (no list is written then).

#include "ds41_sort_memory.cuh"
#include "page_sort_bench.cuh"

#include <filesystem>
#include <thread>

// Reads `bytes` of the files in `dir`, largest first, as a loader does. The number of bytes read.
static size_t read_files(const std::string& dir, size_t bytes) {
    std::vector<std::pair<uintmax_t, std::filesystem::path>> files;
    std::error_code e;
    for (const auto& f : std::filesystem::directory_iterator(dir, e)) if (f.is_regular_file(e)) files.emplace_back(f.file_size(e), f.path());
    std::sort(files.rbegin(), files.rend());
    std::vector<char> buffer(size_t{4} << 20);
    size_t done = 0;
    for (const auto& f : files) {
        std::FILE* in = done < bytes ? std::fopen(f.second.c_str(), "rb") : nullptr;
        if (!in) continue;
        std::setvbuf(in, nullptr, _IONBF, 0);
        while (done < bytes) { const size_t k = std::fread(buffer.data(), 1, std::min(buffer.size(), bytes - done), in); if (k == 0) break; done += k; }
        std::fclose(in);
    }
    return done;
}

constexpr size_t kLarge = size_t{512} << 20;
struct Slab { const uint8_t* p; size_t bytes, first, pages; double gbps; };

int main(int argc, char** argv) {
    std::string slabs = "1x9000,1x3242,1x1588,6x450,1x3000,9x1830+4+1,18x2210+4+1,9x2500+4+1,3x3730+4+1", sort, csv, between, files, again; double leave = 6.0; int seed = 1; long before = 0, settle = 3000, extra = 0;
    for (int i = 1; i + 1 < argc; i += 2) {
        if (!std::strcmp(argv[i], "--slabs")) slabs = argv[i + 1];
        else if (!std::strcmp(argv[i], "--sort")) sort = argv[i + 1];
        else if (!std::strcmp(argv[i], "--leave")) leave = std::atof(argv[i + 1]);
        else if (!std::strcmp(argv[i], "--seed")) seed = std::atoi(argv[i + 1]);
        else if (!std::strcmp(argv[i], "--csv")) csv = argv[i + 1];
        else if (!std::strcmp(argv[i], "--between")) between = argv[i + 1];
        else if (!std::strcmp(argv[i], "--again")) again = argv[i + 1];
        else if (!std::strcmp(argv[i], "--files")) files = argv[i + 1];
        else if (!std::strcmp(argv[i], "--extra")) extra = std::max(0L, std::atol(argv[i + 1]));
        else if (!std::strcmp(argv[i], "--settle")) settle = std::atol(argv[i + 1]);
        else if (!std::strcmp(argv[i], "--before")) before = std::atol(argv[i + 1]);
        else { std::fprintf(stderr, "unknown argument %s\n", argv[i]); return 2; }
    }
    if (!(leave >= 4.0) || (!sort.empty() && sort != "ab" && sort != "ba" && sort != "turns" && sort != "each")) { std::fprintf(stderr, "--leave from 4, --sort ab, ba, turns or each\n"); return 2; }
    const size_t floor_bytes = static_cast<size_t>(leave * 1073741824.0);
    std::vector<size_t> want;
    for (size_t at = 0; at < slabs.size();) {
        const size_t end = std::min(slabs.find(',', at), slabs.size()); const std::string group = slabs.substr(at, end - at); at = end + 1;
        const size_t x = group.find('x'); const long times = x == std::string::npos ? 1 : std::atol(group.c_str());
        std::vector<size_t> one;
        for (size_t k = x == std::string::npos ? 0 : x + 1; k < group.size();) { const size_t e = std::min(group.find('+', k), group.size()); const long mib = std::atol(group.substr(k, e - k).c_str()); if (mib < 1) { std::fprintf(stderr, "--slabs: %s\n", group.c_str()); return 2; } one.push_back(static_cast<size_t>(mib) << 20); k = e + 1; }
        for (long k = 0; k < times; ++k) want.insert(want.end(), one.begin(), one.end());
    }
    const auto split = [](const std::string& list) { std::vector<std::string> v; for (size_t at = 0; at < list.size();) { const size_t e = std::min(list.find(',', at), list.size()); v.push_back(list.substr(at, e - at)); at = e + 1; } return v; };
    using ds41::sort_memory::available_bytes;
    CK(cudaSetDevice(0));
    std::printf("%zu MiB available\n", available_bytes() >> 20);
    if (before > 0) {
        if (available_bytes() < floor_bytes + (static_cast<size_t>(before) << 20)) { std::printf("RESULT not measured, too little memory\n"); return 1; }
        void* p = nullptr; CK(cudaMalloc(&p, static_cast<size_t>(before) << 20));
    }
    using namespace ds41::sort_memory;
    SortedMemory memory;
    size_t planned = 0; // host memory that --between wants while the pages are held
    for (const std::string& item : split(between)) if (item.rfind("pin:", 0) == 0 || item.rfind("touch:", 0) == 0) planned += static_cast<size_t>(std::clamp(std::atol(item.c_str() + item.find(':') + 1), 0L, 1000L)) << 30;
    if (!sort.empty()) {
        const Order order = sort == "ba" ? Order::kTwoThenOne : sort == "turns" ? Order::kTurns : Order::kOneThenTwo;
        const Result r = sort == "each" ? memory.take(floor_bytes + planned, 3500.0) : sort_free_memory(floor_bytes, 3500.0, order);
        if (r.state != State::kSorted) { std::printf("RESULT not measured, the memory was not put in order: %s\n", r.why); return 1; }
        std::printf("sorted in this process (%s): %zu pages, %d of kind 1, %d of kind 2, taken in %.2f s, sorted in %.2f s, given back in %.2f s\n", sort.c_str(),
                    r.pages, r.sort.pages[1], r.sort.pages[2], r.take_ms * 1e-3, r.sort.ms * 1e-3, r.give_ms * 1e-3);
    }
    std::vector<std::vector<char>> touched;
    const auto act = [&](const std::string& item) { // "wait:1000" and so on. false: not done
        const size_t colon = item.find(':'), gib = size_t{1} << 30;
        const std::string what = item.substr(0, colon); char* end = nullptr;
        const long much = colon == std::string::npos ? 0 : std::strtol(item.c_str() + colon + 1, &end, 10);
        if (much < 1 || much > (what == "wait" ? 3600000L : 1000L) || *end) { std::printf("RESULT not measured, unknown action %s\n", item.c_str()); return false; }
        const auto t = std::chrono::steady_clock::now(); const size_t bytes = static_cast<size_t>(much) * gib;
        if ((what == "pin" || what == "touch") && available_bytes() < floor_bytes + bytes) { std::printf("RESULT not measured, too little memory for %s\n", what.c_str()); return false; }
        if (what == "wait") std::this_thread::sleep_for(std::chrono::milliseconds(much));
        else if (what == "read") { const size_t b = read_files(files, bytes); if (b != bytes) { std::printf("RESULT not measured, only %zu MiB of files read\n", b >> 20); return false; } }
        else if (what == "pin") for (long k = 0; k < much; ++k) { void* p = nullptr; CK(cudaMallocHost(&p, gib)); std::memset(p, 1, gib); }
        else if (what == "touch") for (long k = 0; k < much; ++k) touched.emplace_back(gib, char(1));
        else { std::printf("RESULT not measured, unknown action %s\n", item.c_str()); return false; }
        std::printf("%s in %.2f s, %zu MiB available\n", item.c_str(), since(t), available_bytes() >> 20);
        std::fflush(stdout);
        return true;
    };
    for (const std::string& item : split(between)) if (!act(item)) return 1;
    memory.leave(floor_bytes);
    std::vector<Slab> got;
    std::vector<const uint8_t*> page;
    std::vector<int> owner;
    for (const size_t bytes : want) {
        const bool large = bytes >= kLarge;
        if (available_bytes() + (large ? std::min(memory.held_bytes(), bytes) : 0) < floor_bytes + bytes) { std::printf("RESULT not measured, the memory was at its floor after %zu of %zu allocations\n", got.size(), want.size()); return 1; }
        void* p = nullptr;
        if (large) CK(memory.malloc(&p, bytes, static_cast<size_t>(extra))); else CK(cudaMalloc(&p, bytes));
        // Whole 2 MiB pieces of the address range. Small allocations share pages and are not looked at.
        const size_t a = (reinterpret_cast<size_t>(p) + ps::kPageBytes - 1) / ps::kPageBytes, b = (reinterpret_cast<size_t>(p) + bytes) / ps::kPageBytes;
        got.push_back({static_cast<const uint8_t*>(p), bytes, page.size(), b > a ? b - a : 0, 0.0});
        for (size_t q = a; q < b; ++q) { page.push_back(reinterpret_cast<const uint8_t*>(q * ps::kPageBytes)); owner.push_back(static_cast<int>(got.size()) - 1); }
    }
    if (sort == "each") std::printf("%zu MiB of sorted pages were left, %d large allocations did not get all pages from them\n", memory.held_bytes() >> 20, memory.not_exchanged());
    if (memory.end().state == State::kBroken) return 2;
    const size_t n = page.size();
    std::printf("%zu allocations, %zu pages, %zu MiB available left\n", got.size(), n, available_bytes() >> 20);
    std::this_thread::sleep_for(std::chrono::milliseconds(settle)); // the driver still cleans what was given back
    // Speed: random sets of 128 pages inside every allocation of 512 MiB or more.
    SetSpeed speed;
    const auto measure = [&](const char* when) {
        std::mt19937 rng(static_cast<unsigned>(seed)); // the same pages every time
        double time = 0.0, bytes = 0.0; std::vector<double> gbps;
        for (Slab& s : got) {
            if (s.bytes < kLarge) continue;
            std::vector<uint32_t> all(s.pages), list;
            for (size_t i = 0; i < s.pages; ++i) all[i] = static_cast<uint32_t>(reinterpret_cast<size_t>(page[s.first + i]) / ps::kPageBytes);
            for (int k = 0; k < 6; ++k) { std::shuffle(all.begin(), all.end(), rng); list.insert(list.end(), all.begin(), all.begin() + kSet); }
            s.gbps = quant(speed(list), .5);
            gbps.push_back(s.gbps); bytes += static_cast<double>(s.bytes); time += static_cast<double>(s.bytes) / s.gbps;
        }
        std::printf("RESULT speed of the %zu large allocations%s: %.1f GB/s over all bytes (%.1f to %.1f)\n", gbps.size(), when, bytes / std::max(1e-9, time), quant(gbps, 0.0), quant(gbps, 1.0));
        std::fflush(stdout);
    };
    measure("");
    // Kinds of all pages, wherever they lie.
    const auto start = std::chrono::steady_clock::now();
    auto elapsed = [start]() { return 1e3 * since(start); };
    ps::GpuReader reader(nullptr, 0);
    for (const uint8_t* p : page) (void)reader.number(p); // 0, 1, 2 ...
    std::vector<uint8_t> kinds(n);
    ps::Report r;
    ps::PageSorter<ps::GpuReader, decltype(elapsed)> sorter(reader, elapsed, n, 6000.0, nullptr, static_cast<uint64_t>(seed));
    const bool ok = sorter.run(kinds.data(), r);
    char line[512]; ps::print_line(line, sizeof line, r, ok);
    std::printf("%s\n", line);
    finish(reader);
    const bool known = ok && !r.one_kind;
    std::printf("large allocations in their order, share of kind 1 in %% and GB/s:\n   ");
    int large = 0, seen = 0, pure95 = 0, changes = 0, last = 0; double lowest = 1.0, sum = 0.0;
    for (const Slab& s : got) {
        if (s.gbps == 0.0) continue;
        ++large;
        size_t one = 0, all = 0; for (size_t i = s.first; i < s.first + s.pages; ++i) if (kinds[i]) { ++all; one += kinds[i] == 1; }
        if (!known || all * 10 < s.pages * 9) { std::printf(" ?:%.0f", s.gbps); continue; } // kinds of less than 90 % of the pages say nothing
        const double share = static_cast<double>(one) / static_cast<double>(all), pure = std::max(share, 1.0 - share);
        const int main_kind = share >= 0.5 ? 1 : 2;
        ++seen; pure95 += pure >= 0.95; lowest = std::min(lowest, pure); sum += pure;
        changes += last && last != main_kind; last = main_kind;
        std::printf(" %.0f:%.0f", 100.0 * share, s.gbps);
    }
    std::printf("\n");
    if (!known) { std::printf("RESULT %s\n", r.one_kind ? "practically one kind everywhere" : "KINDS NOT KNOWN"); return ok ? 3 : 1; }
    size_t small = 0, main_small = 0; // smaller allocations: 512 pages in a row at a time, if 90 % of them are known
    std::vector<uint8_t> rest; for (const Slab& s : got) if (s.gbps == 0.0) rest.insert(rest.end(), kinds.begin() + static_cast<std::ptrdiff_t>(s.first), kinds.begin() + static_cast<std::ptrdiff_t>(s.first + s.pages));
    for (size_t i = 0; i < rest.size(); i += 512) { size_t c[3] = {0, 0, 0}; for (size_t k = i; k < std::min(rest.size(), i + 512); ++k) ++c[rest[k]]; if (c[0] * 10 <= c[1] + c[2] + c[0]) { small += c[1] + c[2]; main_small += std::max(c[1], c[2]); } }
    if (seen == 0) { std::printf("RESULT KINDS NOT KNOWN\n"); return 1; }
    size_t equal[2] = {0, 0}, pairs[2] = {0, 0}; const size_t far[2] = {1, 1024};
    double mean = 0.0; size_t have = 0; for (const uint8_t k : kinds) if (k) { ++have; mean += k == 1; } mean /= static_cast<double>(std::max<size_t>(1, have));
    double corr[2] = {0.0, 0.0};
    for (int d = 0; d < 2; ++d) {
        for (size_t i = 0; i + far[d] < n; ++i) if (kinds[i] && kinds[i + far[d]]) { ++pairs[d]; equal[d] += kinds[i] == kinds[i + far[d]]; corr[d] += ((kinds[i] == 1) - mean) * ((kinds[i + far[d]] == 1) - mean); }
        corr[d] /= std::max(1e-9, mean * (1.0 - mean)) * static_cast<double>(std::max<size_t>(1, pairs[d]));
    }
    std::printf("RESULT kinds of %d large allocations: %d are 95 %% or more of one kind, mean purity %.1f %%, lowest %.1f %%, main kind changes %d times"
                " | smaller ones: %zu pages known, purity in pieces of 1 GiB %.1f %% (0 pages: nothing to say) | neighbours equal %.1f %%, correlation %.2f at 1 page, %.2f at 1024\n",
                seen, pure95, 100.0 * sum / std::max(1, seen), 100.0 * lowest, changes, small,
                100.0 * static_cast<double>(main_small) / static_cast<double>(std::max<size_t>(1, small)),
                100.0 * static_cast<double>(equal[0]) / static_cast<double>(std::max<size_t>(1, pairs[0])), corr[0], corr[1]);
    if (!csv.empty()) {
        std::FILE* f = std::fopen(csv.c_str(), "w");
        bool written = f != nullptr;
        for (size_t i = 0; written && i < n; ++i) written = std::fprintf(f, "%zu,%d,%d\n", i, owner[i], kinds[i]) > 0;
        if (f && std::fclose(f) != 0) written = false;
        if (!written) { std::printf("%s not written\n", csv.c_str()); return 2; }
    }
    for (const std::string& item : split(again)) { if (!act(item)) return 1; measure((" after " + item).c_str()); }
    return seen == large ? 0 : 1;
}
