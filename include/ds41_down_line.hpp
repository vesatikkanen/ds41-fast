// One line in the log of a node when ds41_engine_destroy() has come to its end, on every way out of it. Without this line nobody
// knows how the engine ended: killed, crashed on the way down, or left at once behind an error, as a worker does when the control
// link breaks. The server may still write lines of its own behind it.
//
// It is no promise about memory: what a drive may still write into stays behind (the NVMe tier, the buffers of the experts).
#pragma once
#include <cstdint>
#include <cstdio>

namespace ds41 {

class DownLine {
public:
    explicit DownLine(uint32_t rank, std::FILE* to = stderr) noexcept : rank_(rank), to_(to) {}
    ~DownLine() {
        std::fprintf(to_, deleted_ ? "[ds41_engine] rank=%u is down\n"
                                   : "[ds41_engine] rank=%u is down, but its memory stays until the process ends\n", rank_);
    }
    DownLine(const DownLine&) = delete;
    DownLine& operator=(const DownLine&) = delete;
    void engine_deleted() noexcept { deleted_ = true; }

private:
    const uint32_t   rank_;
    std::FILE* const to_;
    bool             deleted_ = false;
};

} // namespace ds41
