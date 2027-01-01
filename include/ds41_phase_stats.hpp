#pragma once

#include <algorithm>
#include <array>
#include <chrono>
#include <condition_variable>
#include <mutex>
#include <thread>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#if defined(__unix__) || defined(__APPLE__)
#include <poll.h>
#endif

namespace ds41::phase_stats {

// One engine, one serialized step owner. Times include waits inside a command.
// Never retain request IDs, token values, tensor dimensions or individual samples.
enum Phase { Step, Draft, Forward, Prefill, Vision, Other, Idle };
using Clock = std::chrono::steady_clock;
using Micros = std::chrono::microseconds;

inline bool enabled(const char* flag) noexcept {
    return flag && std::strcmp(flag, "1") == 0;
}

struct Bin {
    uint64_t count = 0, total_us = 0, peak_us = 0;
    void add(uint64_t us) noexcept {
        ++count;
        total_us += us;
        peak_us = std::max(peak_us, us);
    }
};

struct Snapshot {
    int rank = 0;
    std::array<Bin, Idle> bins{};

    void print(FILE* out) const noexcept {
        static constexpr const char* names[] = {"step", "draft", "forward", "prefill", "vision", "other"};
        static_assert(sizeof(names) / sizeof(*names) == Idle);
        for (int i = 0; i < Idle; ++i) {
            const auto& b = bins[i];
            if (b.count == 0) continue;
#if defined(__unix__) || defined(__APPLE__)
            // Best effort on a slow diagnostic pipe. Do not change the shared
            // descriptor flags. The next report includes any skipped counts.
            const int fd = ::fileno(out);
            if (fd >= 0) {
                pollfd sink{fd, POLLOUT, 0};
                if (::poll(&sink, 1, 0) != 1 || !(sink.revents & POLLOUT) ||
                    (sink.revents & (POLLERR | POLLHUP | POLLNVAL))) return;
            }
#endif
            (void)std::fprintf(out, "[ds41_phase] rank=%d phase=%s count=%llu total_us=%llu peak_us=%llu\n",
                               rank, names[i], static_cast<unsigned long long>(b.count),
                               static_cast<unsigned long long>(b.total_us),
                               static_cast<unsigned long long>(b.peak_us));
        }
    }
};

// One pending snapshot at most. Never wait on the sink or the reporter
// mutex from the step thread. Dropped samples roll into the next totals.
class Reporter {
    std::mutex mutex_;
    std::condition_variable wake_;
    Snapshot pending_{};
    bool ready_ = false, stopping_ = false;
    std::thread worker_;

    void run(FILE* out) {
        std::unique_lock<std::mutex> lock(mutex_);
        for (;;) {
            wake_.wait(lock, [this] { return stopping_ || ready_; });
            if (!ready_) return;
            const auto snapshot = pending_;
            ready_ = false;
            lock.unlock();
            snapshot.print(out);
            lock.lock();
        }
    }

public:
    explicit Reporter(bool active, FILE* out) {
        if (active) worker_ = std::thread(&Reporter::run, this, out);
    }
    ~Reporter() {
        if (!worker_.joinable()) return;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            stopping_ = true;
        }
        wake_.notify_one();
        worker_.join();
    }

    bool offer(const Snapshot& snapshot) {
        std::unique_lock<std::mutex> lock(mutex_, std::try_to_lock);
        if (!lock) return false;
        pending_ = snapshot;
        ready_ = true;
        wake_.notify_one();
        return true;
    }
};

struct Counters {
    const bool active;
    Snapshot totals{};
    Clock::time_point next{};
    Reporter reporter;

    explicit Counters(bool on = enabled(std::getenv("DS41_PHASE_STATS")), FILE* out = stderr)
        : active(on), reporter(on, out) {}

    void finish(int rank, Phase phase, Clock::time_point start, Clock::time_point end) {
        if (!active || phase == Idle) return;
        totals.rank = rank;
        totals.bins[phase].add(std::chrono::duration_cast<Micros>(end - start).count());
        constexpr auto minute = std::chrono::seconds(60);
        if (next == Clock::time_point{}) next = start + minute;
        if (end >= next && reporter.offer(totals)) next = end + minute;
    }
};

struct Timer {
    Phase phase = Idle;
    Clock::time_point start{};

    void begin(Phase kind) noexcept {
        phase = kind;
        if (kind != Idle) start = Clock::now();
    }

    void finish(Counters& counters, int rank, bool success) const {
        if (success && phase != Idle) counters.finish(rank, phase, start, Clock::now());
    }
};

} // namespace ds41::phase_stats
