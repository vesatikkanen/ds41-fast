// tests/test_down_line_host.cpp: the line of an engine that is down (include/ds41_down_line.hpp)

#include "ds41_down_line.hpp"

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>

#define CHECK(cond)                                                              \
    do {                                                                         \
        if (!(cond)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            std::exit(1);                                                        \
        }                                                                        \
    } while (0)

enum class End { kDeleted, kReturn, kThrow };

static std::string line_of(End end) {
    std::FILE* f = std::tmpfile();
    CHECK(f);
    const auto destroy = [&] {
        ds41::DownLine down(1u, f);
        try {
            if (end == End::kThrow) throw std::runtime_error("release");
            if (end == End::kReturn) return;
            down.engine_deleted();
        } catch (...) {
        }
    };
    destroy();
    std::rewind(f);
    char text[256] = {};
    const size_t n = std::fread(text, 1, sizeof(text) - 1, f);
    std::fclose(f);
    return {text, n};
}

static size_t count(const std::string& s, const std::string& what) {
    size_t n = 0;
    for (size_t at = 0; (at = s.find(what, at)) != std::string::npos; at += what.size()) ++n;
    return n;
}

int main() {
    const std::string good = "[ds41_engine] rank=1 is down\n";
    CHECK(line_of(End::kDeleted) == good);
    for (const End e : {End::kReturn, End::kThrow}) {
        const std::string l = line_of(e);
        CHECK(l.rfind("[ds41_engine] rank=1 is down, but its memory stays", 0) == 0 && l.back() == '\n' && count(l, "\n") == 1);
    }

    // The engine: the line covers every way out, and the short form comes only behind the deletion.
    std::ifstream in("src/engine/14_c_api.cuh");
    std::stringstream all;
    all << in.rdbuf();
    const std::string src = all.str(), head = "\nvoid ds41_engine_destroy(ds41_engine_t* engine) {\n";
    const size_t at = src.find(head);
    CHECK(at != std::string::npos);
    const std::string body = src.substr(at + 1, src.find("\n}\n", at) - at);
    CHECK(body.find("{\n    if (!engine) return;\n    ds41::DownLine down(engine->cfg.rank);\n") != std::string::npos);
    CHECK(count(body, "down.engine_deleted();") == 1);
    CHECK(body.find("        delete engine;\n        down.engine_deleted();\n    } catch (...) {") != std::string::npos);
    std::puts("test_down_line_host: OK");
    return 0;
}
