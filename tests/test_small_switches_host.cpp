// tests/test_small_switches_host.cpp: the two lines about small speed switches (include/ds41_small_switches.hpp)

#include "ds41_small_switches.hpp"

#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

static void check(const std::string& got, const std::string& want) {
    if (got == want) return;
    std::fprintf(stderr, "FAIL: got '%s', want '%s'\n", got.c_str(), want.c_str());
    std::exit(1);
}

int main() {
    using ds41::small_switches_line;
    std::vector<ds41::SmallSwitch> all = {{"fold", 0u, true, 0u}, {"scratch", 0u}, {"copy", 0u, true, 0u}};
    for (const bool end : {false, true}) {
        check(small_switches_line(0u, {}, end), "");
        check(small_switches_line(0u, all, end), ""); // all off
    }
    all[2].used = 9u; // a count without the switch says nothing
    check(small_switches_line(0u, all, true), "");

    all[0].value = 1u;
    all[2].value = 24u;
    all[2].used = 5000000000u;
    check(small_switches_line(1u, all, false), "[ds41_engine] rank=1 small switches: fold=1 copy=24\n");
    check(small_switches_line(1u, all, true), "[ds41_engine] rank=1 small switches used: fold=0 copy=5000000000\n"); // never used is said too

    all = {{"scratch", 2u}}; // nothing counts it
    check(small_switches_line(3u, all, false), "[ds41_engine] rank=3 small switches: scratch=2\n");
    check(small_switches_line(3u, all, true), "");
    std::puts("PASS test_small_switches_host");
}
