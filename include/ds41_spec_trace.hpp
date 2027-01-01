// include/ds41_spec_trace.hpp: one JSON line per decode step, for offline studies of the draft policy.
//
// Test only, rank 0 only, off unless DS41_SPEC_TRACE names a file. The lines hold token ids of prompts and answers.
//   DS41_SPEC_TRACE=<file>        "req" line per request (prompt, temperature, seed), then one line per step
//   DS41_SPEC_TRACE_ROOT=<K,...>  (not for sampling with exact token or block verification, whose text needs its drafts)
//                                 draft K tokens at every position but verify none of them, so that the file has the
//                                 drafts for every position of the text. Request number i takes entry i of the list.
// The output of a request does not depend on either setting. Steps of several requests get a shorter line without
// tokens: rows, times, reads, and per request the survival of each draft, how many were verified and accepted.
#ifndef DS41_SPEC_TRACE_HPP
#define DS41_SPEC_TRACE_HPP

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace ds41::spec_trace {

inline constexpr int kMaxK = 8;

inline double ms_between(std::chrono::steady_clock::time_point a, std::chrono::steady_clock::time_point b) noexcept {
    return std::chrono::duration<double, std::milli>(b - a).count();
}

// Depths of DS41_SPEC_TRACE_ROOT, 1 to 8 each. Anything else in the list is skipped.
inline std::vector<int> parse_roots(const char* e) {
    std::vector<int> out;
    for (const char* p = e; p != nullptr && *p != '\0';) {
        char* end = nullptr;
        const long v = std::strtol(p, &end, 10);
        if (end == p) { ++p; continue; }
        if (v >= 1 && v <= kMaxK) out.push_back(static_cast<int>(v));
        p = end;
    }
    return out;
}

// What rank 0 did behind the pass for JSON schemas, top_p, top_k and min_p. Part of "commit".
struct Redraw {
    int    rows       = 0;   // drawn again (schemas), or gathered (the filters)
    double ms         = 0.0; // the whole time: masks, draws, gathers
    double filter_ms  = 0.0; // of that the filters on the CPU
    int    short_rows = 0;   // of `rows`: settled by DS41_FILTER_SHORTLIST without the full filter
    int    pass_rows  = 0;   // not in `rows`: settled by the lists of the pass, without a gather (DS41_FILTER_PASS_LIST)
};

struct Step {
    using Clock = std::chrono::steady_clock;
    uint64_t req = 0;
    int      pos = 0;            // position of the first token of this step
    char     source = '-';       // n: drafter, p: prompt lookup, c: other copies, -: none
    int      drafted = 0;        // drafts before any pruning
    int      vocab = 0;          // rows of the vocabulary that the draft model read on this rank
    int32_t  draft[kMaxK]{};
    float    conf[kMaxK]{};
    bool     has_top = false;    // the three best candidates of each depth and their probabilities
    int32_t  prim[kMaxK]{}, sib[kMaxK]{}, sib2[kMaxK]{};
    double   p1[kMaxK]{}, p2[kMaxK]{}, p3[kMaxK]{};
    int      copy_match = 0, copy_n = 0; // what prompt lookup offers here, used or not
    int32_t  copy[kMaxK]{};
    int      verified = 0, neural = 0, rows = 1, accepted = 0, forks = 0;
    bool     fork_hit = false;
    std::vector<int32_t> emitted;
    Redraw   redraw;
    double   p_cold = 0.0;
    Clock::time_point begin{}, draft0{}, draft1{}, fwd0{}, fwd1{};
};

// A step of several requests.
struct BatchStep {
    struct Request {
        uint64_t req = 0;
        char     source = '-';      // n: drafter, p: prompt lookup, e: copy with changes, c: other copies, -: none
        int      drafted = 0;       // drafts with a survival estimate
        float    survival[kMaxK]{};
        int      verified = 0, accepted = 0, emitted = 0;
        int      neural = 0;        // of the verified, from the drafter: with source n the others are a copy behind them
    };
    int    rows = 0;                // verified rows with the roots
    int    drafters = 0, depth = 0; // requests and depth of the draft pass
    Redraw redraw;
    double p_cold = 0.0;
    Step::Clock::time_point begin{}, fwd0{}, fwd1{};
    std::vector<Request> requests;
};

class Tracer {
public:
    Tracer() = default;
    Tracer(const Tracer&) = delete;
    Tracer& operator=(const Tracer&) = delete;
    ~Tracer() { if (f_) std::fclose(f_); }

    void open_from_env() {
        const char* path = std::getenv("DS41_SPEC_TRACE");
        if (f_ || !path || path[0] == '\0') return;
        f_ = std::fopen(path, "w");
        if (f_) roots_ = parse_roots(std::getenv("DS41_SPEC_TRACE_ROOT"));
    }
    bool on() const noexcept { return f_ != nullptr; }

    // Draft depth of this request in root mode, 0 in a normal trace. `serial` is the number of its admission: a client can use
    // the number of a request again.
    int root_depth(uint64_t serial) {
        if (!f_ || roots_.empty()) return 0;
        note_request(serial);
        return roots_[(seen_ - 1u) % roots_.size()];
    }

    template <typename Prompt>
    void begin_request(uint64_t serial, uint64_t req, const Prompt& prompt, float temperature, uint64_t seed) {
        if (!f_ || (header_serial_ == serial && header_valid_)) return;
        note_request(serial);
        header_serial_ = serial;
        header_valid_ = true;
        std::fprintf(f_, "{\"req\":%llu,\"T\":%.3f,\"seed\":%llu,\"root\":%d,\"prompt\":", static_cast<unsigned long long>(req),
                     static_cast<double>(temperature), static_cast<unsigned long long>(seed), root_depth(serial));
        list(prompt.data(), static_cast<int>(prompt.size()));
        std::fputs("}\n", f_);
        have_end_ = false;
    }

    // The token behind the prompt of a request with a JSON schema: what the pass drew, what is left after the redraw (-1: a fault), and
    // the redraw. The request can still fail behind this token, if the schema has no way to go on.
    void first_token(uint64_t req, int32_t drawn, int32_t got, int redrawn, double redraw_ms) {
        if (!f_) return;
        std::fprintf(f_, "{\"first\":%llu,\"tok\":[%d,%d],\"rd\":[%d,%.3f]}\n", static_cast<unsigned long long>(req), drawn, got,
                     redrawn, redraw_ms);
        std::fflush(f_);
    }

    // `lookups` and `misses` are the running totals of the expert cache, `read_bytes` the bytes read ahead.
    void write(const Step& s, uint64_t lookups, uint64_t misses, uint64_t wait_ns) {
        if (!f_) return;
        const auto now = Step::Clock::now();
        std::fprintf(f_, "{\"r\":%llu,\"p\":%d,\"src\":\"%c\",\"kd\":%d,\"v\":%d,\"d\":", static_cast<unsigned long long>(s.req), s.pos,
                     s.source, s.drafted, s.vocab);
        list(s.draft, s.drafted);
        std::fputs(",\"c\":", f_);
        list(s.conf, s.drafted);
        if (s.has_top) {
            std::fputs(",\"prim\":", f_); list(s.prim, s.drafted);
            std::fputs(",\"sib\":", f_);  list(s.sib, s.drafted);
            std::fputs(",\"sib2\":", f_); list(s.sib2, s.drafted);
            std::fputs(",\"p1\":", f_);   list(s.p1, s.drafted);
            std::fputs(",\"p2\":", f_);   list(s.p2, s.drafted);
            std::fputs(",\"p3\":", f_);   list(s.p3, s.drafted);
        }
        std::fprintf(f_, ",\"cm\":%d,\"cd\":", s.copy_match);
        list(s.copy, s.copy_n);
        std::fprintf(f_, ",\"kv\":%d,\"kn\":%d,\"m\":%d,\"acc\":%d,\"nf\":%d,\"fh\":%d,\"e\":", s.verified, s.neural, s.rows,
                     s.accepted, s.forks, s.fork_hit ? 1 : 0);
        list(s.emitted.data(), static_cast<int>(s.emitted.size()));
        // Milliseconds: since the last step ended, plan, draft, prepare, verify pass, commit.
        std::fprintf(f_, ",\"t\":[%.3f,%.3f,%.3f,%.3f,%.3f,%.3f],\"lk\":%llu,\"ms\":%llu,\"nw\":%.3f,\"pc\":%.4f",
                     have_end_ ? ms_between(end_, s.begin) : -1.0, ms_between(s.begin, s.draft0), ms_between(s.draft0, s.draft1),
                     ms_between(s.draft1, s.fwd0), ms_between(s.fwd0, s.fwd1), ms_between(s.fwd1, now),
                     static_cast<unsigned long long>(lookups - lookups_), static_cast<unsigned long long>(misses - misses_),
                     static_cast<double>(wait_ns - wait_ns_) * 1e-6, s.p_cold);
        end_line(s.redraw);
        lookups_ = lookups;
        misses_ = misses;
        wait_ns_ = wait_ns;
        if ((++lines_ & 15u) == 0u || s.emitted.size() != static_cast<size_t>(s.accepted) + 1u) std::fflush(f_);
        end_ = Step::Clock::now();
        have_end_ = true;
    }

    void write(const BatchStep& s, uint64_t lookups, uint64_t misses, uint64_t wait_ns) {
        if (!f_) return;
        const auto now = Step::Clock::now();
        std::fprintf(f_, "{\"C\":%zu,\"m\":%d,\"nb\":%d,\"kb\":%d,\"q\":[", s.requests.size(), s.rows, s.drafters, s.depth);
        bool first = true;
        for (const auto& r : s.requests) {
            std::fprintf(f_, "%s{\"r\":%llu,\"src\":\"%c\",\"sv\":", first ? "" : ",",
                         static_cast<unsigned long long>(r.req), r.source);
            list(r.survival, r.drafted);
            std::fprintf(f_, ",\"k\":%d,\"kn\":%d,\"a\":%d,\"e\":%d}", r.verified, r.neural, r.accepted, r.emitted);
            first = false;
        }
        // Milliseconds: since the last step ended, up to the verify pass, verify pass, commit.
        std::fprintf(f_, "],\"t\":[%.3f,%.3f,%.3f,%.3f],\"lk\":%llu,\"ms\":%llu,\"nw\":%.3f,\"pc\":%.4f",
                     have_end_ ? ms_between(end_, s.begin) : -1.0, ms_between(s.begin, s.fwd0), ms_between(s.fwd0, s.fwd1),
                     ms_between(s.fwd1, now), static_cast<unsigned long long>(lookups - lookups_),
                     static_cast<unsigned long long>(misses - misses_), static_cast<double>(wait_ns - wait_ns_) * 1e-6, s.p_cold);
        end_line(s.redraw);
        lookups_ = lookups;
        misses_ = misses;
        wait_ns_ = wait_ns;
        if ((++lines_ & 15u) == 0u) std::fflush(f_);
        end_ = Step::Clock::now();
        have_end_ = true;
    }

private:
    void note_request(uint64_t serial) noexcept {
        if (seen_ == 0u || last_serial_ != serial) { last_serial_ = serial; ++seen_; }
    }
    void end_line(const Redraw& r) {
        std::fprintf(f_, ",\"rd\":[%d,%.3f,%.3f,%d,%d]}\n", r.rows, r.ms, r.filter_ms, r.short_rows, r.pass_rows);
    }
    void put(int32_t v) { std::fprintf(f_, "%d", v); }
    void put(float v)   { std::fprintf(f_, "%.5g", static_cast<double>(v)); }
    void put(double v)  { std::fprintf(f_, "%.5g", v); }
    template <typename T> void list(const T* v, int n) {
        std::fputc('[', f_);
        for (int i = 0; i < n; ++i) {
            if (i) std::fputc(',', f_);
            put(v[i]);
        }
        std::fputc(']', f_);
    }

    std::FILE* f_ = nullptr;
    std::vector<int> roots_;
    uint64_t last_serial_ = 0, seen_ = 0, header_serial_ = 0, lines_ = 0;
    uint64_t lookups_ = 0, misses_ = 0, wait_ns_ = 0;
    bool header_valid_ = false, have_end_ = false;
    Step::Clock::time_point end_{};
};

} // namespace ds41::spec_trace

#endif // DS41_SPEC_TRACE_HPP
