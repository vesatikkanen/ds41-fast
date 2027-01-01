#pragma once

// ============================================================================
// include/ds41_sched_fifo_guard.hpp — Shared Linux SCHED_FIFO RT-Budget Guard
//
// Guards Linux real-time thread elevation sites (RoCE proxy, TP2 NVMe proxy,
// Engram io_uring worker) against Linux RT-group bandwidth throttling
// (`/proc/sys/kernel/sched_rt_runtime_us = 950000`, i.e. 50 ms forced freeze
// every 1 s on busy-spinning FIFO threads). Only allows `SCHED_FIFO` when
// `sched_rt_runtime_us == -1` (unlimited RT budget). Note: on Linux 6.12+
// without `CONFIG_RT_GROUP_SCHED`, the fair-class deadline server is governed
// separately by the kernel scheduler.
// ============================================================================

#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

#if defined(__linux__)
#include <pthread.h>
#include <sched.h>
#endif

namespace ds41::sched_guard {

enum class SchedFifoGuardReason : uint8_t {
    kAllowed          = 0u, // sched_rt_runtime_us == -1 and prio > 0
    kDisabledByConfig = 1u, // sched_fifo_prio <= 0
    kUnreadableProc   = 2u, // /proc/sys/kernel/sched_rt_runtime_us missing or unreadable
    kMalformedProc    = 3u, // non-integer or trailing garbage
    kThrottledBudget  = 4u, // sched_rt_runtime_us != -1 (e.g. default 950000)
};

inline const char* sched_fifo_guard_reason_name(SchedFifoGuardReason r) noexcept {
    switch (r) {
        case SchedFifoGuardReason::kAllowed:          return "allowed";
        case SchedFifoGuardReason::kDisabledByConfig: return "disabled";
        case SchedFifoGuardReason::kUnreadableProc:   return "proc_unreadable";
        case SchedFifoGuardReason::kMalformedProc:    return "proc_malformed";
        case SchedFifoGuardReason::kThrottledBudget:  return "rt_throttling_active";
        default:                                      return "unknown";
    }
}

struct SchedFifoDecision {
    bool                 allow         = false;
    SchedFifoGuardReason reason        = SchedFifoGuardReason::kDisabledByConfig;
    long long            rt_runtime_us = 0;
};

enum class SchedFifoApplyStatus : uint8_t {
    kSkipped = 0u,
    kApplied = 1u,
    kDenied  = 2u,
};

struct SchedFifoApplyResult {
    SchedFifoApplyStatus status   = SchedFifoApplyStatus::kSkipped;
    SchedFifoDecision    decision{};
    int                  err_code = 0;
};

inline SchedFifoDecision evaluate_sched_rt_runtime_str(const char* text, int sched_fifo_prio) noexcept {
    SchedFifoDecision d{};
    if (sched_fifo_prio <= 0) {
        d.allow  = false;
        d.reason = SchedFifoGuardReason::kDisabledByConfig;
        return d;
    }
    if (!text) {
        d.allow  = false;
        d.reason = SchedFifoGuardReason::kUnreadableProc;
        return d;
    }
    while (*text == ' ' || *text == '\t') ++text;
    if (*text == '\0' || *text == '\n' || *text == '\r') {
        d.allow  = false;
        d.reason = SchedFifoGuardReason::kMalformedProc;
        return d;
    }
    errno = 0;
    char* end = nullptr;
    const long long val = std::strtoll(text, &end, 10);
    if (errno != 0 || end == text) {
        d.allow  = false;
        d.reason = SchedFifoGuardReason::kMalformedProc;
        return d;
    }
    while (*end == ' ' || *end == '\t' || *end == '\r' || *end == '\n') ++end;
    if (*end != '\0') {
        d.allow  = false;
        d.reason = SchedFifoGuardReason::kMalformedProc;
        return d;
    }
    d.rt_runtime_us = val;
    if (val == -1LL) {
        d.allow  = true;
        d.reason = SchedFifoGuardReason::kAllowed;
    } else {
        d.allow  = false;
        d.reason = SchedFifoGuardReason::kThrottledBudget;
    }
    return d;
}

inline SchedFifoDecision check_sched_fifo_guard(
    int sched_fifo_prio,
    const char* proc_path = "/proc/sys/kernel/sched_rt_runtime_us"
) noexcept {
    if (sched_fifo_prio <= 0) {
        return SchedFifoDecision{false, SchedFifoGuardReason::kDisabledByConfig, 0};
    }
    if (!proc_path || proc_path[0] == '\0') {
        return SchedFifoDecision{false, SchedFifoGuardReason::kUnreadableProc, 0};
    }
    std::FILE* fp = std::fopen(proc_path, "r");
    if (!fp) {
        return SchedFifoDecision{false, SchedFifoGuardReason::kUnreadableProc, 0};
    }
    char buf[64]{};
    const size_t nread = std::fread(buf, 1u, sizeof(buf) - 1u, fp);
    const int f_err = std::ferror(fp);
    std::fclose(fp);
    if (f_err != 0 || nread == 0u) {
        return SchedFifoDecision{false, SchedFifoGuardReason::kUnreadableProc, 0};
    }
    buf[nread] = '\0';
    return evaluate_sched_rt_runtime_str(buf, sched_fifo_prio);
}

// Generic testable elevation driver: calls `elevate_fn(sched_fifo_prio)` ONLY when
// `check_sched_fifo_guard(sched_fifo_prio, proc_path).allow` is true.
template <typename ElevateFn>
inline SchedFifoApplyResult apply_sched_fifo_guarded(
    int sched_fifo_prio,
    const char* proc_path,
    ElevateFn&& elevate_fn
) noexcept {
    SchedFifoApplyResult res{};
    res.decision = check_sched_fifo_guard(sched_fifo_prio, proc_path);
    if (!res.decision.allow) {
        res.status = SchedFifoApplyStatus::kSkipped;
        return res;
    }
    const int rc = elevate_fn(sched_fifo_prio);
    res.err_code = rc;
    res.status   = (rc == 0) ? SchedFifoApplyStatus::kApplied : SchedFifoApplyStatus::kDenied;
    return res;
}

inline SchedFifoApplyResult elevate_current_thread_sched_fifo_guarded(
    const char* log_tag,
    int core_id,
    int sched_fifo_prio,
    const char* proc_path = "/proc/sys/kernel/sched_rt_runtime_us"
) noexcept {
    if (sched_fifo_prio <= 0) {
        return SchedFifoApplyResult{
            SchedFifoApplyStatus::kSkipped,
            SchedFifoDecision{false, SchedFifoGuardReason::kDisabledByConfig, 0},
            0
        };
    }
#if defined(__linux__)
    const char* tag = (log_tag && log_tag[0] != '\0') ? log_tag : "ds41";
    const SchedFifoApplyResult res = apply_sched_fifo_guarded(
        sched_fifo_prio,
        proc_path,
        [](int prio) noexcept -> int {
            struct sched_param sp{};
            sp.sched_priority = prio;
            return ::pthread_setschedparam(::pthread_self(), SCHED_FIFO, &sp);
        });
    if (res.status == SchedFifoApplyStatus::kApplied) {
        std::fprintf(stderr,
            "[%s] cpu=%d SCHED_FIFO(prio=%d) active (sched_rt_runtime_us=-1)\n",
            tag, core_id, sched_fifo_prio);
    } else if (res.status == SchedFifoApplyStatus::kDenied) {
        std::fprintf(stderr,
            "[%s] cpu=%d SCHED_FIFO(prio=%d) denied (rc=%d); keeping current policy\n",
            tag, core_id, sched_fifo_prio, res.err_code);
    } else {
        std::fprintf(stderr,
            "[%s] cpu=%d SCHED_FIFO(prio=%d) skipped (%s, sched_rt_runtime_us=%lld); keeping current policy\n",
            tag, core_id, sched_fifo_prio,
            sched_fifo_guard_reason_name(res.decision.reason), res.decision.rt_runtime_us);
    }
    return res;
#else
    (void)log_tag;
    (void)core_id;
    (void)proc_path;
    return SchedFifoApplyResult{
        SchedFifoApplyStatus::kSkipped,
        SchedFifoDecision{false, SchedFifoGuardReason::kUnreadableProc, 0},
        0
    };
#endif
}

} // namespace ds41::sched_guard
