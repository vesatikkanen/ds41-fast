#include "ds41_phase_stats.hpp"

#include <cerrno>
#include <fcntl.h>
#include <unistd.h>

using namespace ds41::phase_stats;

static void check(bool ok) {
    if (!ok) std::abort();
}

// A full pipe must not stall the step thread or prevent reporter shutdown.
static void full_pipe() {
    int p[2];
    check(pipe(p) == 0);
    const int flags = fcntl(p[1], F_GETFL);
    check(flags >= 0);
    check(fcntl(p[1], F_SETFL, flags | O_NONBLOCK) == 0);
    char fill[4096]{};
    while (write(p[1], fill, sizeof(fill)) > 0) {}
    while (write(p[1], fill, 1) > 0) {}
    check(errno == EAGAIN);
    check(fcntl(p[1], F_SETFL, flags) == 0);
    FILE* out = fdopen(p[1], "w");
    check(out != nullptr);
    check(std::setvbuf(out, nullptr, _IONBF, 0) == 0);
    {
        Counters stats(true, out);
        const Clock::time_point start{};
        for (int i = 1; i <= 500; ++i)
            stats.finish(1, Forward, start, start + std::chrono::seconds(61 * i));
        check(stats.totals.bins[Forward].count == 500);
    }
    check(!(fcntl(p[1], F_GETFL) & O_NONBLOCK));
    close(p[0]);
    std::fclose(out);
}

int main() {
    alarm(10);
    full_pipe();
    check(enabled("1") && !enabled(nullptr) && !enabled("0") && !enabled("10"));
    char storage[512]{};
    FILE* dest = fmemopen(storage, sizeof(storage), "w+");
    check(dest != nullptr);
    const Clock::time_point start{};
    const auto minute = std::chrono::seconds(60);
    {
        Counters off(false, dest);
        off.finish(2, Draft, start, start + minute);
        check(!off.totals.bins[Draft].count);
    }
    // Hold the sink lock through the step. A synchronous writer would
    // re-enter the lock and write before the snapshot is released.
    {
        Counters stats(true, dest);
        Timer timer;
        timer.begin(Step);
        timer.finish(stats, 2, false);
        check(!stats.totals.bins[Step].count);
        stats.finish(2, Idle, start, start + minute);
        stats.finish(2, Draft, start, start + Micros(9));
        stats.finish(2, Draft, start, start + Micros(5));
        check(std::ftell(dest) == 0);
        flockfile(dest);
        stats.finish(2, Forward, start + minute, start + minute + Micros(42));
        while (stats.next == start + minute) {
            std::this_thread::yield();
            stats.finish(2, Other, start + minute, start + minute + Micros(50));
        }
        check(std::ftell(dest) == 0);
        stats.finish(2, Prefill, start + minute, start + minute + Micros(51));
        funlockfile(dest);
    }
    std::rewind(dest);
    char buf[256]{};
    check(std::fgets(buf, sizeof(buf), dest) != nullptr);
    check(!std::strcmp(buf, "[ds41_phase] rank=2 phase=draft count=2 total_us=14 peak_us=9\n"));
    check(std::fgets(buf, sizeof(buf), dest) != nullptr);
    check(!std::strcmp(buf, "[ds41_phase] rank=2 phase=forward count=1 total_us=42 peak_us=42\n"));
    if (std::fgets(buf, sizeof(buf), dest)) check(std::strstr(buf, "phase=other ") != nullptr);
    check(!std::fgets(buf, sizeof(buf), dest));
    std::fclose(dest);
    alarm(0);
}
