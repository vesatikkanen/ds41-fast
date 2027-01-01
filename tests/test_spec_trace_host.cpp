// Host test of include/ds41_spec_trace.hpp: list parser, root depths per request, one valid JSON line per step.
#include "ds41_spec_trace.hpp"

#include <algorithm>
#include <cassert>
#include <cstring>
#include <fstream>
#include <iostream>
#include <iterator>

using namespace ds41::spec_trace;

int main() {
    assert(parse_roots(nullptr).empty() && parse_roots("").empty() && parse_roots("0,9,x").empty());
    assert((parse_roots("5,8") == std::vector<int>{5, 8}));

    unsetenv("DS41_SPEC_TRACE");
    { Tracer off; off.open_from_env(); assert(!off.on() && off.root_depth(1) == 0); }

    const std::string path = std::string(std::getenv("TMPDIR") ? std::getenv("TMPDIR") : "/tmp") + "/ds41_spec_trace_test.jsonl";
    setenv("DS41_SPEC_TRACE", path.c_str(), 1);
    setenv("DS41_SPEC_TRACE_ROOT", "5,7", 1);
    {
        Tracer t;
        t.open_from_env();
        assert(t.on());
        const std::vector<int32_t> prompt{1, 2, 3};
        assert(t.root_depth(1) == 5 && t.root_depth(1) == 5);
        t.begin_request(1, 10, prompt, 0.0f, 7);
        t.begin_request(1, 10, prompt, 0.0f, 7); // written once
        Step s;
        s.req = 10; s.pos = 3; s.source = 'n'; s.drafted = 2; s.draft[0] = 4; s.draft[1] = 5; s.conf[0] = 0.5f;
        s.emitted = {4};
        t.write(s, 100, 10, 2000000);
        s.redraw = {3, 4.5, 0.25, 2, 5};
        t.write(s, 150, 12, 3000000);
        BatchStep b;
        b.redraw = {8, 9.5, 1.5, 7, 0};
        b.requests.resize(2);
        t.write(b, 150, 12, 3000000);
        t.first_token(11, 7, 9, 1, 2.5);
        assert(t.root_depth(2) == 7 && t.root_depth(3) == 5);
        BatchStep copies; // a copy of three tokens behind two of the drafter, and a copy alone
        copies.rows = 10; copies.drafters = 1; copies.depth = 2;
        BatchStep::Request behind, alone;
        behind.req = 12; behind.source = 'n'; behind.drafted = 2; behind.survival[0] = 0.5f; behind.verified = 5; behind.neural = 2; behind.accepted = 4; behind.emitted = 5;
        alone.req = 13; alone.source = 'e'; alone.verified = 3; alone.accepted = 3; alone.emitted = 4;
        copies.requests = {behind, alone};
        t.write(copies, 160, 12, 3000000);
        t.begin_request(4, 10, std::vector<int32_t>{8}, 1.0f, 9); // another request with a number that was used before
    }
    std::ifstream f(path);
    const std::string all((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    assert(std::count(all.begin(), all.end(), '\n') == 7);
    assert(all.find("{\"req\":10,\"T\":1.000,\"seed\":9,\"root\":7,\"prompt\":[8]}") != std::string::npos);
    assert(all.find("{\"C\":2,\"m\":10,\"nb\":1,\"kb\":2,\"q\":[{\"r\":12,\"src\":\"n\",\"sv\":[0.5,0],\"k\":5,\"kn\":2,\"a\":4,\"e\":5},"
                    "{\"r\":13,\"src\":\"e\",\"sv\":[],\"k\":3,\"kn\":0,\"a\":3,\"e\":4}]") != std::string::npos);
    assert(all.find("{\"req\":10,\"T\":0.000,\"seed\":7,\"root\":5,\"prompt\":[1,2,3]}") == 0);
    assert(all.find("\"d\":[4,5],\"c\":[0.5,0]") != std::string::npos);
    assert(all.find("\"lk\":50,\"ms\":2,\"nw\":1.000") != std::string::npos); // differences, not totals
    assert(all.find("{\"first\":11,\"tok\":[7,9],\"rd\":[1,2.500]}\n") != std::string::npos);
    assert(all.find(",\"rd\":[0,0.000,0.000,0,0]}\n") != std::string::npos && all.find(",\"rd\":[3,4.500,0.250,2,5]}\n") != std::string::npos);
    assert(all.find("{\"C\":2,") != std::string::npos && all.find(",\"rd\":[8,9.500,1.500,7,0]}\n") != std::string::npos);
    std::remove(path.c_str());
    std::cout << "spec_trace: all tests passed\n";
    return 0;
}
