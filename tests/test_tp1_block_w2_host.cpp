#include "ds41_prefill_w2_staging.hpp"
#include "ds41_tp2_prefill_tma.hpp"

#include <cassert>
#include <cstdio>
#include <fstream>
#include <string>

namespace tma = ds41::tp2_prefill_tma;

static bool check(int rows, int fault = 0) {
    int job = 0;
    for (int base = 0; base < rows; base += 1024)
        for (int band = 0; band < 20; band += 4)
            for (int m = base; m < std::min(rows, base + 1024); m += 128)
                for (int n = band; n < band + 4; ++n, ++job) {
                    int off = job / 20 * 128, col = job % 20;
                    p39e::block_w2(rows, off, col);
                    if (fault == 1 && job == 1) col = 0; // duplicate
                    if (fault == 2 && m >= 1024) off -= 1024; // tail wraps
                    if (fault == 3 && m < 256) off ^= 128; // bijection, wrong order
                    if (off != m || col != n) return false;
                }
    return job == (rows + 127) / 128 * 20;
}

// Mean distinct payload bytes in groups of 48 consecutive jobs, over all 48 starting phases.
struct Traffic {
    double x = 0, w = 0;
    void add(int rows, bool block) {
        int last_w[20];
        std::fill_n(last_w, 20, -48);
        std::vector<int> last_x((rows + 127) / 128, -48);
        for (int job = 0; job < int(last_x.size()) * 20; ++job) {
            int m = job / 20 * 128, n = job % 20;
            if (block) p39e::block_w2(rows, m, n);
            x += std::min(48, job - last_x[m / 128]) * std::min(128, rows - m) * 2304 / 48.;
            w += std::min(48, job - last_w[n]) * 256 * 1152 / 48.;
            last_x[m / 128] = last_w[n] = job;
        }
    }
};

int main() {
    for (int world = 1; world <= 4; ++world) {
        assert(tma::parse_block_w2("1", world, true) == (world == 1));
        assert(!tma::parse_block_w2("1", world, false));
        for (const char* s : {"", "0", "01", "1x", "2"}) assert(!tma::parse_block_w2(s, world, true));
        assert(!tma::parse_block_w2(nullptr, world, true));
    }
    for (bool enabled : {false, true}) for (bool joined : {false, true})
        for (int m : {0, 16384, 32767, 32768, 65536})
            assert(tma::use_block_w2(enabled, joined, m) == (enabled && joined && m >= 32768));
    for (int m = 0; m <= 2049; ++m) assert(check(m));
    for (int m : {16383, 16384, 32768, 65535, 98304}) assert(check(m));
    for (int fault : {1, 2, 3}) assert(!check(1025, fault));

    std::ifstream in("tests/w1w3_routes_32k.txt");
    std::string label;
    assert(std::getline(in, label) && label[0] == '#');
    Traffic before[2], after[2];
    int layers[2]{}, layer;
    while (in >> label >> layer) {
        assert(label == "prose" || label == "code");
        const int i = label == "code";
        assert(layer == layers[i]++);
        int sum = 0;
        for (int e = 0, m; e < 384; ++e) {
            assert(in >> m && m >= 0 && m <= 32768 && check(m));
            sum += m;
            before[i].add(m, false);
            after[i].add(m, true);
        }
        assert(sum == 6 * 32768);
    }
    for (int i : {0, 1}) {
        assert(layers[i] == 20);
        const auto a = before[i], b = after[i];
        std::printf("%s GB/layer X %.4f -> %.4f W %.4f -> %.4f\n", i ? "code" : "prose",
                    a.x / 2e10, b.x / 2e10, a.w / 2e10, b.w / 2e10);
        assert(a.x + a.w > b.x + b.w);
    }
}
