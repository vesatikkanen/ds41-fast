// One line in the log of a node for the small speed switches that are really in use, behind the agreement of the nodes, and one
// at a clean end with how often each of them did something. Without them nobody can tell from a log that such a switch works.
#pragma once
#include <cstdint>
#include <string>
#include <vector>

namespace ds41 {

struct SmallSwitch {
    const char* name;
    uint64_t    value;           // what this node uses, 0: not in use
    bool        counted = false;
    uint64_t    used    = 0;
};

// Empty if there is nothing to say, so a node with the shipped settings writes no line.
inline std::string small_switches_line(uint32_t rank, const std::vector<SmallSwitch>& all, bool at_end) {
    std::string text;
    for (const SmallSwitch& s : all) {
        if (s.value == 0u || (at_end && !s.counted)) continue;
        text += std::string(" ") + s.name + "=" + std::to_string(at_end ? s.used : s.value);
    }
    if (text.empty()) return text;
    return "[ds41_engine] rank=" + std::to_string(rank) + " small switches" + (at_end ? " used:" : ":") + text + "\n";
}

} // namespace ds41
