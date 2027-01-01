// tools/ds41_sort_memory.cu: puts the free memory of a Spark in order before a server starts (include/ds41_sort_memory.cuh)
//
//   ds41_sort_memory [--leave GiB] [--order ab|ba|turns]
//
// Takes the free memory but --leave GiB (6, at least 4), finds the two kinds of its pages, gives them back kind after kind and ends.
// Start it when nothing else runs, before the server and not beside it. It takes 5 to 10 s, now and then up to 20 s, and ends itself after 35 s. No root rights, no files, nothing is written, nothing stays behind if it is interrupted.
// It changes nothing if another process uses the GPU before it starts or when it has taken the memory. In the 3 s of sorting after
// that it does not look again, so start nothing meanwhile. Linux gives its file cache away for this, as it does for a server.
//
// Exit code: 0 done. 1 not done, everything is as before. 2 wrong argument. 3 nothing to do, one kind already.

#include "ds41_sort_memory.cuh"

#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <string>

#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>

// Is this the only process on the GPU? Prints the others.
static bool alone() noexcept {
    std::FILE* p = popen("timeout -k 1 3 nvidia-smi --query-compute-apps=pid,name --format=csv,noheader 2>/dev/null", "r");
    if (!p) return false;
    char line[256];
    bool ok = true;
    while (std::fgets(line, sizeof line, p)) {
        long pid = 0;
        if (std::sscanf(line, "%ld", &pid) == 1 && pid != static_cast<long>(getpid())) { ok = false; std::fprintf(stderr, "The GPU is in use: %s", line); }
    }
    if (pclose(p) != 0) { ok = false; std::fprintf(stderr, "nvidia-smi does not answer, cannot tell whether the GPU is free\n"); }
    return ok;
}

// Only one copy at a time: a name that Linux gives to one process and takes back when it ends. No file.
static bool only_copy() {
    sockaddr_un a{};
    a.sun_family = AF_UNIX;
    static const char name[] = "ds41_sort_memory"; // behind a zero byte: the abstract name space
    std::memcpy(a.sun_path + 1, name, sizeof name - 1);
    const int fd = socket(AF_UNIX, SOCK_DGRAM | SOCK_CLOEXEC, 0); // stays open until the end
    return fd >= 0 && bind(fd, reinterpret_cast<const sockaddr*>(&a), static_cast<socklen_t>(offsetof(sockaddr_un, sun_path) + sizeof name)) == 0;
}

int main(int argc, char** argv) {
    using namespace ds41::sort_memory;
    double leave = 6.0;
    Order order = Order::kOneThenTwo;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i], v = i + 1 < argc ? argv[i + 1] : "";
        char* end = nullptr;
        if (a == "--leave" && !v.empty() && (leave = std::strtod(v.c_str(), &end), *end == 0)) ++i;
        else if (a == "--order" && (v == "ab" || v == "ba" || v == "turns")) { order = v == "ab" ? Order::kOneThenTwo : v == "ba" ? Order::kTwoThenOne : Order::kTurns; ++i; }
        else { std::fprintf(stderr, "ds41_sort_memory [--leave GiB, at least 4] [--order ab|ba|turns]\n"); return 2; }
    }
    if (!(leave >= 4.0 && leave < 1024.0)) { std::fprintf(stderr, "--leave: at least 4 GiB\n"); return 2; }
    alarm(35); // the signal ends the process, and the driver takes all memory back
    if (!only_copy()) { std::fprintf(stderr, "another ds41_sort_memory is running, nothing done\n"); return 1; }
    if (!alone()) return 1;
    if (cudaSetDevice(0) != cudaSuccess) { std::fprintf(stderr, "no CUDA device\n"); return 1; }
    const Result r = sort_free_memory(static_cast<size_t>(leave * 1073741824.0), 3500.0, order, alone);
    return r.state == State::kSorted ? 0 : r.state == State::kNotNeeded ? 3 : 1;
}
