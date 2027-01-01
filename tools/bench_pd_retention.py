#!/usr/bin/env python3
"""Paired Prefill/Decode coexistence retention and Issue #90 no-writer benchmark.

Measures four arms on an isolated ds41-serve instance using Python 3 stdlib only:
  1. Pure P: cold long prefill alone (end-to-end prompt tok/s and TTFT).
  2. Pure D: N concurrent resident decode streams alone (steady-state event/s,
     estimated completion-apportioned tok/s, and ITL percentiles).
  3. Mixed P+D: N resident decode streams running concurrently with a cold long
     prefill shock injected after every resident reaches --ready-events.
  4. Issue #90 (no-writer): zero resident decoders; a cold short prompt arrives
     at controlled fractions of the solo long TTFT while a cold long prefill is
     in flight.

Every arm enforces explicit cached_tokens == 0 (never defaulting missing fields
to 0), full resident overlap across the half-open shock window [send, first_text),
and SHA-256 greedy answer parity between paired pure and concurrent arms.

Inspired by Neon's paired retention benchmark in tu95/sparking (4425c2f1, MIT);
independent implementation for ds41-fast.
"""

from __future__ import annotations

import argparse
import concurrent.futures as futures
from dataclasses import asdict, dataclass
import hashlib
import http.client
import json
import math
import os
import sys
import threading
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple
import urllib.parse
import uuid


SCHEMA_VERSION = "ds41_bench_pd_retention_v1"


class BenchmarkError(RuntimeError):
    """Raised on HTTP/SSE/protocol or trial-validity failures."""


@dataclass(frozen=True)
class StreamRecord:
    label: str
    send_ns: int
    event_ns: Tuple[int, ...]
    first_text_ns: int
    last_text_ns: int
    end_ns: int
    prompt_tokens: int
    completion_tokens: int
    cached_tokens: int
    finish_reason: Optional[str]
    text: str
    digest: str

    @property
    def ttft_s(self) -> float:
        return (self.first_text_ns - self.send_ns) / 1e9

    @property
    def total_s(self) -> float:
        return (self.end_ns - self.send_ns) / 1e9


def check(cond: bool, message: str) -> None:
    if not cond:
        raise BenchmarkError(message)


def nearest_rank(sorted_vals: Sequence[float], quantile: float) -> float:
    check(len(sorted_vals) > 0, "empty sample for percentile")
    idx = max(0, min(len(sorted_vals) - 1, math.ceil(quantile * len(sorted_vals)) - 1))
    return sorted_vals[idx]


def gap_stats_ms(
    records: Sequence[StreamRecord],
    w_start_ns: int,
    w_end_ns: int,
) -> Dict[str, Any]:
    """Compute crossing inter-event gap percentiles across [w_start_ns, w_end_ns).

    Every consecutive pair (a, b) with a < w_end_ns and b > w_start_ns is counted
    once in full (even when the gap straddles a window boundary).
    """
    gaps: List[float] = []
    for rec in records:
        ts = rec.event_ns
        for a, b in zip(ts, ts[1:]):
            if a < w_end_ns and b > w_start_ns:
                gaps.append((b - a) / 1e6)
    gaps.sort()
    if not gaps:
        return {"count": 0, "p50_ms": None, "p95_ms": None, "p99_ms": None, "max_ms": None}
    return {
        "count": len(gaps),
        "p50_ms": round(nearest_rank(gaps, 0.50), 3),
        "p95_ms": round(nearest_rank(gaps, 0.95), 3),
        "p99_ms": round(nearest_rank(gaps, 0.99), 3),
        "max_ms": round(gaps[-1], 3),
    }


def window_decode_rates(
    records: Sequence[StreamRecord],
    w_start_ns: int,
    w_end_ns: int,
    trace_tokens_in_window: Optional[int] = None,
) -> Dict[str, Any]:
    """Compute honest resident decode delivery rates over half-open [w_start_ns, w_end_ns).

    - d_event_rate: exact delivered nonempty SSE events/s in [w_start_ns, w_end_ns).
      Because ds41-serve can pace SSE delivery during long prefills, this measures
      client-visible post-pacing delivery rate.
    - d_tok_exact_rate: exact tokens/s ONLY when synchronized trace token counts are
      provided; otherwise None (HTTP SSE alone cannot certify exact token timing).
    - d_tok_est_rate: estimated tokens/s by apportioning each resident's post-first
      completion_tokens uniformly across its post-first SSE events (applied identically
      to pure and mixed arms; clearly labeled as an estimate).
    """
    check(w_end_ns > w_start_ns, "non-positive measurement window")
    t_s = (w_end_ns - w_start_ns) / 1e9
    events_in_window = 0
    est_tokens_in_window = 0.0
    for rec in records:
        in_win = 0
        post_first_in_win = 0
        for idx, ts in enumerate(rec.event_ns):
            if w_start_ns <= ts < w_end_ns:
                in_win += 1
                if idx > 0:
                    post_first_in_win += 1
        events_in_window += in_win
        post_first_total = len(rec.event_ns) - 1
        if post_first_total > 0 and rec.completion_tokens > 1:
            est_tokens_in_window += post_first_in_win * ((rec.completion_tokens - 1) / post_first_total)
    exact_rate = (
        round(trace_tokens_in_window / t_s, 3)
        if trace_tokens_in_window is not None
        else None
    )
    return {
        "window_s": round(t_s, 6),
        "events_in_window": events_in_window,
        "d_event_rate": round(events_in_window / t_s, 3),
        "d_tok_exact_rate": exact_rate,
        "d_tok_est_rate": round(est_tokens_in_window / t_s, 3),
    }


def compute_pd_retention(
    pure_p: StreamRecord,
    pure_d: Sequence[StreamRecord],
    mixed_p: StreamRecord,
    mixed_d: Sequence[StreamRecord],
    ready_events: int,
    min_overlap_s: float,
    pure_trace_tokens: Optional[int] = None,
    mixed_trace_tokens: Optional[int] = None,
) -> Dict[str, Any]:
    """Validate and summarize matched Pure P, Pure D, and Mixed P+D arms."""
    check(len(pure_d) > 0 and len(pure_d) == len(mixed_d), "mismatched resident counts")
    check(pure_p.cached_tokens == 0 and mixed_p.cached_tokens == 0,
          f"cold prefill contaminated: pure_cached={pure_p.cached_tokens} mixed_cached={mixed_p.cached_tokens}")
    check(all(r.cached_tokens == 0 for r in pure_d) and all(r.cached_tokens == 0 for r in mixed_d),
          "resident decode stream had non-zero cached_tokens")
    check(pure_p.prompt_tokens == mixed_p.prompt_tokens and pure_p.prompt_tokens > 0,
          f"cold prompt_tokens mismatch: pure={pure_p.prompt_tokens} mixed={mixed_p.prompt_tokens}")
    for i, (pd_r, md_r) in enumerate(zip(pure_d, mixed_d)):
        check(pd_r.prompt_tokens == md_r.prompt_tokens,
              f"resident {i} prompt_tokens mismatch: pure={pd_r.prompt_tokens} mixed={md_r.prompt_tokens}")

    p_parity = pure_p.digest == mixed_p.digest
    d_parity = all(pd_r.digest == md_r.digest for pd_r, md_r in zip(pure_d, mixed_d))
    check(p_parity, f"cold prefill answer parity mismatch: pure={pure_p.digest[:12]} mixed={mixed_p.digest[:12]}")
    check(d_parity, "resident decode answer parity mismatch between pure D and mixed P+D")

    # Mixed half-open shock window W = [mixed_p.send_ns, mixed_p.first_text_ns).
    w_start_ns = mixed_p.send_ns
    w_end_ns = mixed_p.first_text_ns
    w_s = (w_end_ns - w_start_ns) / 1e9
    check(w_s >= min_overlap_s, f"shock window too short ({w_s:.4f}s < {min_overlap_s:.4f}s)")

    # Every resident must start emitting before W and still emit after W ends.
    for i, rec in enumerate(mixed_d):
        check(rec.first_text_ns < w_start_ns, f"resident {i} started after shock injection")
        check(rec.last_text_ns > w_end_ns, f"resident {i} finished before shock first token (truncated overlap)")

    # Pure D steady-state window: after every resident reaches ready_events, until earliest last event.
    for i, rec in enumerate(pure_d):
        check(len(rec.event_ns) >= ready_events,
              f"pure D resident {i} produced only {len(rec.event_ns)} events (< {ready_events})")
    d_start_ns = max(rec.event_ns[ready_events - 1] for rec in pure_d)
    d_end_ns = min(rec.last_text_ns for rec in pure_d)
    d_s = (d_end_ns - d_start_ns) / 1e9
    check(d_s >= min_overlap_s, f"pure D steady window too short ({d_s:.4f}s < {min_overlap_s:.4f}s)")

    pure_p_s = pure_p.ttft_s
    check(pure_p_s > 0.0, "non-positive pure P TTFT")
    pure_p_rate = pure_p.prompt_tokens / pure_p_s
    mixed_p_rate = mixed_p.prompt_tokens / w_s
    check(pure_p_rate > 0.0, "zero pure P denominator")

    pure_d_rates = window_decode_rates(pure_d, d_start_ns, d_end_ns, pure_trace_tokens)
    mixed_d_rates = window_decode_rates(mixed_d, w_start_ns, w_end_ns, mixed_trace_tokens)
    check(pure_d_rates["d_event_rate"] > 0.0, "zero pure D event-rate denominator")

    p_ret = round(100.0 * mixed_p_rate / pure_p_rate, 2)
    d_event_ret = round(100.0 * mixed_d_rates["d_event_rate"] / pure_d_rates["d_event_rate"], 2)
    d_tok_est_ret = (
        round(100.0 * mixed_d_rates["d_tok_est_rate"] / pure_d_rates["d_tok_est_rate"], 2)
        if pure_d_rates["d_tok_est_rate"] > 0.0
        else None
    )
    d_tok_exact_ret = (
        round(100.0 * mixed_d_rates["d_tok_exact_rate"] / pure_d_rates["d_tok_exact_rate"], 2)
        if (
            pure_d_rates["d_tok_exact_rate"] is not None
            and mixed_d_rates["d_tok_exact_rate"] is not None
            and pure_d_rates["d_tok_exact_rate"] > 0.0
        )
        else None
    )

    return {
        "residents": len(mixed_d),
        "cold_prompt_tokens": mixed_p.prompt_tokens,
        "parity_ok": True,
        "cold_cached_tokens": {"pure": pure_p.cached_tokens, "mixed": mixed_p.cached_tokens},
        "pure_p": {
            "ttft_ms": round(pure_p_s * 1000.0, 2),
            "prompt_tok_s": round(pure_p_rate, 2),
            "digest": pure_p.digest,
        },
        "mixed_p": {
            "ttft_ms": round(w_s * 1000.0, 2),
            "prompt_tok_s": round(mixed_p_rate, 2),
            "digest": mixed_p.digest,
        },
        "pure_d": {
            **pure_d_rates,
            "itl_ms": gap_stats_ms(pure_d, d_start_ns, d_end_ns),
        },
        "mixed_d": {
            **mixed_d_rates,
            "itl_ms": gap_stats_ms(mixed_d, w_start_ns, w_end_ns),
        },
        "retention_pct": {
            "p_prompt_tok_s": p_ret,
            "d_event_rate": d_event_ret,
            "d_tok_est_rate": d_tok_est_ret,
            "d_tok_exact_rate": d_tok_exact_ret,
        },
    }


def compute_issue90_trial(
    offset_frac: float,
    solo_long: StreamRecord,
    solo_short: StreamRecord,
    paired_long: StreamRecord,
    paired_short: StreamRecord,
) -> Dict[str, Any]:
    """Validate and summarize one Issue #90 no-writer (long + short) trial."""
    for name, rec in (
        ("solo_long", solo_long),
        ("solo_short", solo_short),
        ("paired_long", paired_long),
        ("paired_short", paired_short),
    ):
        check(rec.cached_tokens == 0, f"{name} had cached_tokens={rec.cached_tokens} (expected 0)")
    check(solo_long.prompt_tokens == paired_long.prompt_tokens, "long prompt_tokens mismatch")
    check(solo_short.prompt_tokens == paired_short.prompt_tokens, "short prompt_tokens mismatch")
    check(solo_long.digest == paired_long.digest,
          f"long answer parity mismatch: solo={solo_long.digest[:12]} paired={paired_long.digest[:12]}")
    check(solo_short.digest == paired_short.digest,
          f"short answer parity mismatch: solo={solo_short.digest[:12]} paired={paired_short.digest[:12]}")

    injected_before_first = paired_long.send_ns < paired_short.send_ns < paired_long.first_text_ns
    check(
        injected_before_first,
        "Issue #90 short prompt did not arrive strictly inside (long.send, long.first_text)",
    )
    check(solo_short.ttft_s > 0.0 and solo_long.ttft_s > 0.0, "non-positive solo TTFT")

    # Both fractions use the solo TTFT. A slower paired run must not hide late sends.
    delay_ns = paired_short.send_ns - paired_long.send_ns
    baseline_ns = solo_long.first_text_ns - solo_long.send_ns
    return {
        "offset_frac": offset_frac,
        "actual_offset_frac": delay_ns / baseline_ns,
        "send_delay_ms": delay_ns / 1e6,
        "send_drift_ms": (delay_ns - offset_frac * baseline_ns) / 1e6,
        "injected_before_long_first_text": True,
        "overlap_evidence": "before_first_text",
        "parity_ok": True,
        "long_prompt_tokens": paired_long.prompt_tokens,
        "short_prompt_tokens": paired_short.prompt_tokens,
        "solo_short_ttft_ms": round(solo_short.ttft_s * 1000.0, 2),
        "paired_short_ttft_ms": round(paired_short.ttft_s * 1000.0, 2),
        "short_ttft_ratio": round(paired_short.ttft_s / solo_short.ttft_s, 3),
        "solo_long_ttft_ms": round(solo_long.ttft_s * 1000.0, 2),
        "paired_long_ttft_ms": round(paired_long.ttft_s * 1000.0, 2),
        "long_ttft_ratio": round(paired_long.ttft_s / solo_long.ttft_s, 3),
        "solo_long_total_ms": round(solo_long.total_s * 1000.0, 2),
        "paired_long_total_ms": round(paired_long.total_s * 1000.0, 2),
        "short_answered_before_long": paired_short.first_text_ns < paired_long.first_text_ns,
    }


def check_send_drift(trials: Sequence[Dict[str, Any]], limit_ms: Optional[float]) -> None:
    if limit_ms is not None:
        for trial in trials:
            drift = trial["send_drift_ms"]
            check(abs(drift) <= limit_ms, f"Issue #90 send drift {drift:+.3f} ms outside ±{limit_ms} ms")


def _make_conn(url: urllib.parse.SplitResult, timeout: float) -> http.client.HTTPConnection:
    if url.scheme == "https":
        return http.client.HTTPSConnection(url.hostname, url.port, timeout=timeout)
    return http.client.HTTPConnection(url.hostname, url.port, timeout=timeout)


def fetch_model_id(url: urllib.parse.SplitResult, timeout: float) -> str:
    conn = _make_conn(url, timeout)
    try:
        conn.request("GET", url.path.rstrip("/") + "/v1/models")
        resp = conn.getresponse()
        body = resp.read().decode("utf-8", errors="replace")
        check(resp.status == 200, f"/v1/models HTTP {resp.status}: {body[:200]}")
        data = json.loads(body).get("data") or []
        check(len(data) > 0 and isinstance(data[0].get("id"), str), "empty /v1/models response")
        return data[0]["id"]
    finally:
        conn.close()


def fetch_metrics(url: urllib.parse.SplitResult, timeout: float = 5.0) -> Dict[str, int]:
    conn = _make_conn(url, timeout)
    try:
        conn.request("GET", url.path.rstrip("/") + "/metrics")
        resp = conn.getresponse()
        body = resp.read().decode("utf-8", errors="replace")
        check(resp.status == 200, f"/metrics HTTP {resp.status}: {body[:200]}")
        values: Dict[str, int] = {}
        for line in body.splitlines():
            if line.startswith("ds41_") and "{" not in line:
                parts = line.split()
                if len(parts) >= 2 and parts[1].isdecimal():
                    values[parts[0][5:]] = int(parts[1])
        return values
    finally:
        conn.close()


def wait_idle_metrics(
    url: urllib.parse.SplitResult,
    needed_slots: int = 0,
    timeout: float = 3.0,
) -> Dict[str, int]:
    """Wait briefly for cached /metrics counters to report an idle, fault-free server."""
    deadline = time.monotonic() + timeout
    last: Dict[str, int] = {}
    while True:
        last = fetch_metrics(url)
        required = {"active_slots", "queue_depth", "numerical_faults_total"}
        if needed_slots:
            required.add("slots_total")
        missing = sorted(required.difference(last))
        check(not missing, f"missing engine metrics: {missing}")
        check(last["numerical_faults_total"] == 0, f"numerical_faults_total={last['numerical_faults_total']}")
        if needed_slots:
            check(last["slots_total"] >= needed_slots,
                  f"insufficient slots: have {last['slots_total']}, need {needed_slots}")
        # Older engines and servers with the waitlist disabled omit these gauges.
        gauges = ("active_slots", "queue_depth", "waitlist_requests", "scoring_queued", "scoring_active")
        busy = {key: last[key] for key in gauges if last.get(key, 0)}
        if not busy:
            return last
        if time.monotonic() >= deadline:
            raise BenchmarkError(f"server not idle: {busy}")
        time.sleep(0.05)


def finish_arm(url: urllib.parse.SplitResult, before: Dict[str, int], records: Sequence[StreamRecord]) -> None:
    after = wait_idle_metrics(url)
    key = "emitted_tokens_total"
    check(key in before and key in after, "missing emitted token counter")
    delta = after[key] - before[key]
    check(delta >= 0, "emitted token counter reset")
    check(delta == sum(r.completion_tokens for r in records), "unexpected generation during benchmark arm")


def build_resident_prompt(run_id: str, idx: int) -> str:
    return (
        f"Benchmark run {run_id}, resident stream {idx}. "
        "Write a detailed numbered technical handbook of at least 1500 words explaining "
        "industrial water filtration stages, membrane fouling diagnostics, sensor calibration, "
        "pump maintenance schedules, and seasonal flow balancing. "
        "Start immediately with Section 1 without introductory filler."
    )


def build_cold_prompt(run_id: str, tag: str, lines: int) -> str:
    code = f"PD-{run_id[:6].upper()}-{tag.upper()}-913"
    header = f"Run {run_id} cold fixture ({tag}). Reference identifier: {code}.\n"
    body = "".join(
        f"Record {i}: subsystem {(i * 17) % 251} checksum {(i * 31 + 7) % 997} status nominal.\n"
        for i in range(max(1, lines))
    )
    return header + body + "Reply with only the reference identifier from the first line."


def build_payload(model: str, prompt: str, max_tokens: int, seed: int, salt: str) -> bytes:
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "seed": seed,
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
        "cache_salt": salt,
        "enable_thinking": False,
        "reasoning_effort": "none",
        "chat_template_kwargs": {"enable_thinking": False, "thinking": False},
    }
    return json.dumps(body).encode("utf-8")


def stream_chat(
    url: urllib.parse.SplitResult,
    label: str,
    payload: bytes,
    timeout: float,
    ready_at: Optional[int] = None,
    ready_event: Optional[threading.Event] = None,
    barrier: Optional[threading.Barrier] = None,
    on_send: Optional[threading.Event] = None,
) -> StreamRecord:
    conn = _make_conn(url, timeout)
    marks: List[int] = []
    chunks: List[str] = []
    usage: Optional[Dict[str, Any]] = None
    finish_reason: Optional[str] = None
    passed_barrier = False
    try:
        conn.connect()
        path = url.path.rstrip("/") + "/v1/chat/completions"
        conn.putrequest("POST", path)
        conn.putheader("Content-Type", "application/json")
        conn.putheader("Content-Length", str(len(payload)))
        if barrier is not None:
            barrier.wait()
            passed_barrier = True
        send_ns = time.monotonic_ns()
        if on_send is not None:
            on_send.set()
        conn.endheaders(payload)
        resp = conn.getresponse()
        if resp.status != 200:
            err_body = resp.read(512).decode("utf-8", errors="replace").strip()
            retry_after = resp.getheader("Retry-After")
            extra = f" Retry-After={retry_after}" if retry_after else ""
            raise BenchmarkError(f"{label}: HTTP {resp.status}{extra}: {err_body}")
        saw_done = False
        for raw in resp:
            if not raw.startswith(b"data:"):
                continue
            data = raw[5:].strip()
            if data == b"[DONE]":
                saw_done = True
                break
            event = json.loads(data)
            check("error" not in event, f"{label}: stream error: {event.get('error')}")
            if isinstance(event.get("usage"), dict):
                usage = event["usage"]
            for choice in event.get("choices") or []:
                if choice.get("finish_reason") is not None:
                    finish_reason = str(choice["finish_reason"])
                delta = choice.get("delta") or {}
                check(
                    not (delta.get("reasoning_content") or delta.get("reasoning")),
                    f"{label}: unexpected reasoning output while thinking disabled",
                )
                check(not delta.get("tool_calls"), f"{label}: unexpected tool_calls")
                piece = delta.get("content")
                if piece:
                    marks.append(time.monotonic_ns())
                    chunks.append(piece)
                    if ready_event is not None and ready_at is not None and len(marks) == ready_at:
                        ready_event.set()
        check(saw_done, f"{label}: SSE stream ended without [DONE]")
        end_ns = time.monotonic_ns()
    finally:
        if barrier is not None and not passed_barrier:
            barrier.abort()
        conn.close()

    check(len(marks) > 0, f"{label}: no nonempty text events received")
    check(usage is not None, f"{label}: missing final usage payload")
    prompt_tokens = usage.get("prompt_tokens")
    completion_tokens = usage.get("completion_tokens")
    details = usage.get("prompt_tokens_details")
    cached_tokens = details.get("cached_tokens") if isinstance(details, dict) else None
    check(isinstance(prompt_tokens, int) and prompt_tokens > 0, f"{label}: invalid prompt_tokens={prompt_tokens!r}")
    check(
        isinstance(completion_tokens, int) and completion_tokens > 0,
        f"{label}: invalid completion_tokens={completion_tokens!r}",
    )
    check(
        isinstance(cached_tokens, int) and cached_tokens >= 0,
        f"{label}: missing or invalid prompt_tokens_details.cached_tokens={cached_tokens!r}",
    )
    text = "".join(chunks)
    return StreamRecord(
        label=label,
        send_ns=send_ns,
        event_ns=tuple(marks),
        first_text_ns=marks[0],
        last_text_ns=marks[-1],
        end_ns=end_ns,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        cached_tokens=cached_tokens,
        finish_reason=finish_reason,
        text=text,
        digest=hashlib.sha256(text.encode("utf-8")).hexdigest(),
    )


def _collect_job_results(jobs: Sequence[futures.Future]) -> List[StreamRecord]:
    """Wait for all resident futures and surface the underlying root cause over BrokenBarrierError."""
    results: List[StreamRecord] = []
    root_exc: Optional[BaseException] = None
    barrier_exc: Optional[BaseException] = None
    for job in jobs:
        try:
            results.append(job.result())
        except threading.BrokenBarrierError as exc:
            if barrier_exc is None:
                barrier_exc = exc
        except BaseException as exc:
            if root_exc is None:
                root_exc = exc
    if root_exc is not None:
        raise root_exc
    if barrier_exc is not None:
        raise barrier_exc
    return results


def wait_for_ready_signals(
    signals: Sequence[threading.Event],
    jobs: Sequence[futures.Future],
    timeout: float,
) -> None:
    deadline = time.monotonic() + timeout
    while True:
        if any(job.done() and job.exception() is not None for job in jobs):
            _collect_job_results(jobs)
        for i, (signal, job) in enumerate(zip(signals, jobs)):
            if job.done():
                job.result()
                check(signal.is_set(), f"resident {i} finished before the ready barrier")
        pending = next((ev for ev in signals if not ev.is_set()), None)
        if pending is None:
            return
        rem = deadline - time.monotonic()
        check(rem > 0.0, "resident streams did not reach ready barrier in time")
        pending.wait(min(rem, 0.05))


def wait_for_send_signal(
    sent_event: threading.Event,
    job: futures.Future,
    timeout: float,
) -> None:
    deadline = time.monotonic() + timeout
    while not sent_event.is_set():
        if job.done():
            job.result()  # Propagate connection/HTTP error immediately instead of waiting out timeout.
            check(sent_event.is_set(), "long prompt finished without firing send signal")
            return
        rem = deadline - time.monotonic()
        check(rem > 0.0, "long prompt send signal timed out")
        sent_event.wait(min(rem, 0.05))


def run_pure_d(
    url: urllib.parse.SplitResult,
    model: str,
    resident_prompts: Sequence[str],
    decode_max_tokens: int,
    seed: int,
    ready_events: int,
    timeout: float,
    allow_short_decode: bool,
) -> List[StreamRecord]:
    n = len(resident_prompts)
    before = wait_idle_metrics(url, needed_slots=n)
    payloads = [
        build_payload(model, prompt, decode_max_tokens, seed, f"pure-d-{i}-{uuid.uuid4().hex}")
        for i, prompt in enumerate(resident_prompts)
    ]
    barrier = threading.Barrier(n, timeout=min(30.0, timeout))
    with futures.ThreadPoolExecutor(max_workers=n) as pool:
        jobs = [
            pool.submit(stream_chat, url, f"pure_d_{i}", payloads[i], timeout, None, None, barrier)
            for i in range(n)
        ]
        records = _collect_job_results(jobs)
    finish_arm(url, before, records)
    for i, rec in enumerate(records):
        if not allow_short_decode:
            check(
                rec.completion_tokens == decode_max_tokens,
                f"pure D resident {i} stopped early: {rec.completion_tokens}/{decode_max_tokens}",
            )
        check(len(rec.event_ns) >= ready_events,
              f"pure D resident {i} had only {len(rec.event_ns)} events (< {ready_events})")
    return records


def run_mixed_pd(
    url: urllib.parse.SplitResult,
    model: str,
    resident_prompts: Sequence[str],
    cold_prompt: str,
    decode_max_tokens: int,
    cold_max_tokens: int,
    seed: int,
    ready_events: int,
    timeout: float,
    allow_short_decode: bool,
) -> Tuple[StreamRecord, List[StreamRecord]]:
    n = len(resident_prompts)
    before = wait_idle_metrics(url, needed_slots=n + 1)
    res_payloads = [
        build_payload(model, prompt, decode_max_tokens, seed, f"mixed-d-{i}-{uuid.uuid4().hex}")
        for i, prompt in enumerate(resident_prompts)
    ]
    cold_payload = build_payload(model, cold_prompt, cold_max_tokens, seed, f"mixed-p-{uuid.uuid4().hex}")
    barrier = threading.Barrier(n, timeout=min(30.0, timeout))
    signals = [threading.Event() for _ in range(n)]

    with futures.ThreadPoolExecutor(max_workers=n + 1) as pool:
        res_jobs = [
            pool.submit(
                stream_chat,
                url,
                f"mixed_d_{i}",
                res_payloads[i],
                timeout,
                ready_events,
                signals[i],
                barrier,
            )
            for i in range(n)
        ]
        try:
            wait_for_ready_signals(signals, res_jobs, min(60.0, timeout))
            cold_job = pool.submit(stream_chat, url, "mixed_p", cold_payload, timeout)
            cold_rec = cold_job.result()
            res_recs = _collect_job_results(res_jobs)
        except Exception:
            barrier.abort()
            for job in res_jobs:
                job.cancel()
            raise
    finish_arm(url, before, [*res_recs, cold_rec])
    for i, rec in enumerate(res_recs):
        if not allow_short_decode:
            check(
                rec.completion_tokens == decode_max_tokens,
                f"mixed D resident {i} stopped early: {rec.completion_tokens}/{decode_max_tokens}",
            )
    return cold_rec, res_recs


def run_issue90_arm(
    url: urllib.parse.SplitResult,
    model: str,
    long_prompt: str,
    short_prompt: str,
    cold_max_tokens: int,
    short_max_tokens: int,
    seed: int,
    offsets: Sequence[float],
    timeout: float,
    solo_long: Optional[StreamRecord] = None,
    out_record: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    result: Dict[str, Any] = out_record if out_record is not None else {}
    result.setdefault("solo_long", None)
    result.setdefault("solo_short", None)
    result.setdefault("trials", [])

    if solo_long is None:
        before = wait_idle_metrics(url, needed_slots=1)
        long_payload = build_payload(model, long_prompt, cold_max_tokens, seed, f"i90-sl-{uuid.uuid4().hex}")
        solo_long = stream_chat(url, "issue90_solo_long", long_payload, timeout)
        finish_arm(url, before, [solo_long])
    result["solo_long"] = {
        "prompt_tokens": solo_long.prompt_tokens,
        "ttft_ms": round(solo_long.ttft_s * 1000.0, 2),
        "total_ms": round(solo_long.total_s * 1000.0, 2),
        "cached_tokens": solo_long.cached_tokens,
        "digest": solo_long.digest,
    }

    before = wait_idle_metrics(url, needed_slots=1)
    short_payload = build_payload(model, short_prompt, short_max_tokens, seed, f"i90-ss-{uuid.uuid4().hex}")
    solo_short = stream_chat(url, "issue90_solo_short", short_payload, timeout)
    finish_arm(url, before, [solo_short])
    result["solo_short"] = {
        "prompt_tokens": solo_short.prompt_tokens,
        "ttft_ms": round(solo_short.ttft_s * 1000.0, 2),
        "total_ms": round(solo_short.total_s * 1000.0, 2),
        "cached_tokens": solo_short.cached_tokens,
        "digest": solo_short.digest,
    }

    for frac in offsets:
        before = wait_idle_metrics(url, needed_slots=2)
        p_long = build_payload(model, long_prompt, cold_max_tokens, seed, f"i90-pl-{frac}-{uuid.uuid4().hex}")
        p_short = build_payload(model, short_prompt, short_max_tokens, seed, f"i90-ps-{frac}-{uuid.uuid4().hex}")
        long_sent = threading.Event()
        with futures.ThreadPoolExecutor(max_workers=2) as pool:
            long_job = pool.submit(
                stream_chat, url, f"issue90_long_{frac}", p_long, timeout, None, None, None, long_sent
            )
            wait_for_send_signal(long_sent, long_job, min(10.0, timeout))
            delay_s = frac * solo_long.ttft_s
            if delay_s > 0.0:
                time.sleep(delay_s)
            short_job = pool.submit(stream_chat, url, f"issue90_short_{frac}", p_short, timeout)
            paired_short = short_job.result()
            paired_long = long_job.result()
        finish_arm(url, before, [paired_long, paired_short])
        result["trials"].append(
            compute_issue90_trial(frac, solo_long, solo_short, paired_long, paired_short)
        )

    return result


def format_summary_table(receipt: Dict[str, Any]) -> str:
    lines: List[str] = []
    lines.append(f"P/D Retention & Issue #90 Benchmark  model={receipt['model']}  valid={receipt['valid']}")
    pd = receipt.get("pd_retention")
    if pd:
        ret = pd["retention_pct"]
        p_itl = pd["pure_d"]["itl_ms"]
        m_itl = pd["mixed_d"]["itl_ms"]
        lines.append("")
        lines.append("P/D Coexistence Retention (cached=0, greedy parity verified)")
        lines.append(
            f"  {'Metric':<28} {'Pure':>24} {'Mixed P+D':>24} {'Retention':>12}"
        )
        lines.append("  " + "-" * 90)
        lines.append(
            f"  {'P prompt rate (tok/s)':<28} {pd['pure_p']['prompt_tok_s']:>24.2f} "
            f"{pd['mixed_p']['prompt_tok_s']:>24.2f} {ret['p_prompt_tok_s']:>11.2f}%"
        )
        lines.append(
            f"  {'P TTFT (ms)':<28} {pd['pure_p']['ttft_ms']:>24.2f} {pd['mixed_p']['ttft_ms']:>24.2f} {'-':>12}"
        )
        lines.append(
            f"  {'D delivery (events/s)':<28} {pd['pure_d']['d_event_rate']:>24.2f} "
            f"{pd['mixed_d']['d_event_rate']:>24.2f} {ret['d_event_rate']:>11.2f}%"
        )
        est_ret = f"{ret['d_tok_est_rate']:.2f}%" if ret["d_tok_est_rate"] is not None else "n/a"
        lines.append(
            f"  {'D tok/s (est., uniform)':<28} {pd['pure_d']['d_tok_est_rate']:>24.2f} "
            f"{pd['mixed_d']['d_tok_est_rate']:>24.2f} {est_ret:>12}"
        )
        p_itl_s = f"{p_itl['p50_ms']}/{p_itl['p95_ms']}/{p_itl['p99_ms']}/{p_itl['max_ms']}"
        m_itl_s = f"{m_itl['p50_ms']}/{m_itl['p95_ms']}/{m_itl['p99_ms']}/{m_itl['max_ms']}"
        lines.append(
            f"  {'D ITL p50/p95/p99/max (ms)':<28} {p_itl_s:>24} {m_itl_s:>24} {'-':>12}"
        )

    i90 = receipt.get("issue90_no_writer")
    if i90 and i90.get("trials"):
        lines.append("")
        lines.append("Issue #90 No-Writer Arrival (0 residents, cached=0, greedy parity verified)")
        lines.append(
            f"  {'Target':>8} {'Actual':>8} {'Drift ms':>10} {'Short TTFT ms':>14} {'Solo Short ms':>14} {'Short x':>9} "
            f"{'Long TTFT ms':>13} {'Short<Long':>11}"
        )
        lines.append("  " + "-" * 73)
        for tr in i90["trials"]:
            lines.append(
                f"  {tr['offset_frac']:>7.2f}x {tr['actual_offset_frac']:>7.2f}x {tr['send_drift_ms']:>+10.2f} {tr['paired_short_ttft_ms']:>14.2f} "
                f"{tr['solo_short_ttft_ms']:>14.2f} {tr['short_ttft_ratio']:>8.3f}x "
                f"{tr['paired_long_ttft_ms']:>13.2f} {str(tr['short_answered_before_long']):>11}"
            )

    if receipt.get("error"):
        lines.append("")
        lines.append(f"ERROR: {receipt['error']}")
    return "\n".join(lines)


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://127.0.0.1:8199", help="base URL of isolated ds41-serve")
    ap.add_argument("--model", default="", help="model ID (auto-detected from /v1/models if empty)")
    ap.add_argument("--mode", choices=["all", "pd", "issue90"], default="all")
    ap.add_argument("--residents", type=int, default=4, help="concurrent resident decode streams")
    ap.add_argument("--decode-max-tokens", type=int, default=256)
    ap.add_argument("--cold-lines", type=int, default=900, help="synthetic lines for cold long prompt")
    ap.add_argument("--cold-max-tokens", type=int, default=16)
    ap.add_argument("--short-lines", type=int, default=24, help="synthetic lines for Issue #90 short prompt")
    ap.add_argument("--short-max-tokens", type=int, default=16)
    ap.add_argument("--issue90-offsets", default="0.25,0.50,0.75",
                    help="comma-separated fractions of solo long TTFT in (0, 1)")
    ap.add_argument("--max-send-drift-ms", type=float,
                    help="invalidate an Issue #90 run if an actual send misses its target by more than this many ms")
    ap.add_argument("--ready-events", type=int, default=10,
                    help="nonempty SSE events required per resident before shock injection")
    ap.add_argument("--min-overlap-s", type=float, default=0.3,
                    help="minimum valid shock/steady overlap window in seconds")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--timeout", type=float, default=300.0)
    ap.add_argument("--allow-short-decode", action="store_true",
                    help="do not fail if a resident hits EOS before --decode-max-tokens")
    ap.add_argument("--output-json", default="", help="optional path to write JSON receipt")
    args = ap.parse_args(argv)
    parsed_url = urllib.parse.urlsplit(args.url)
    if parsed_url.scheme not in ("http", "https") or not parsed_url.hostname:
        ap.error(f"invalid --url {args.url!r}: expected http:// or https:// URL with hostname")
    if args.residents < 1:
        ap.error("--residents must be >= 1")
    if args.ready_events < 2:
        ap.error("--ready-events must be >= 2")
    if args.min_overlap_s <= 0.0:
        ap.error("--min-overlap-s must be > 0")
    if args.timeout <= 0.0:
        ap.error("--timeout must be > 0")
    if args.max_send_drift_ms is not None and not (0 <= args.max_send_drift_ms < math.inf):
        ap.error("--max-send-drift-ms must be finite and nonnegative")
    offsets: List[float] = []
    for raw in args.issue90_offsets.split(","):
        raw = raw.strip()
        if not raw:
            continue
        val = float(raw)
        if not (0.0 < val < 1.0):
            ap.error(f"invalid --issue90-offsets value {val}: must be in (0, 1)")
        offsets.append(val)
    if args.mode in ("all", "issue90") and not offsets:
        ap.error("--issue90-offsets must specify at least one fraction")
    args.offsets = offsets
    return args


def _validate_output_json_path(path: str) -> None:
    """Fail fast before running arms if --output-json is unwritable or its parent is missing."""
    if not path:
        return
    if os.path.isdir(path):
        raise BenchmarkError(f"--output-json path is a directory: {path}")
    parent = os.path.dirname(os.path.abspath(path))
    if not os.path.isdir(parent):
        raise BenchmarkError(f"--output-json parent directory does not exist: {parent}")
    if not os.access(parent, os.W_OK):
        raise BenchmarkError(f"--output-json parent directory is not writable: {parent}")
    if os.path.exists(path) and not os.access(path, os.W_OK):
        raise BenchmarkError(f"--output-json file is not writable: {path}")


def _format_exc(exc: BaseException) -> str:
    msg = str(exc).strip()
    name = type(exc).__name__
    return f"{name}: {msg}" if msg else name


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    url = urllib.parse.urlsplit(args.url)
    run_id = uuid.uuid4().hex[:12]
    receipt: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "run_id": run_id,
        "url": args.url,
        "model": args.model,
        "mode": args.mode,
        "spec": {
            "residents": args.residents,
            "decode_max_tokens": args.decode_max_tokens,
            "cold_lines": args.cold_lines,
            "cold_max_tokens": args.cold_max_tokens,
            "short_lines": args.short_lines,
            "short_max_tokens": args.short_max_tokens,
            "issue90_offsets": args.offsets,
            "max_send_drift_ms": args.max_send_drift_ms,
            "ready_events": args.ready_events,
            "min_overlap_s": args.min_overlap_s,
            "seed": args.seed,
            "timeout": args.timeout,
            "allow_short_decode": args.allow_short_decode,
        },
        "valid": False,
        "error": None,
        "pd_retention": None,
        "issue90_no_writer": None,
    }

    output_path_ok = True
    try:
        _validate_output_json_path(args.output_json)
    except BenchmarkError as exc:
        output_path_ok = False
        receipt["error"] = _format_exc(exc)
        print(format_summary_table(receipt), flush=True)
        print(f"ERROR: {receipt['error']}", file=sys.stderr, flush=True)
        return 1

    try:
        model = args.model or fetch_model_id(url, min(15.0, args.timeout))
        receipt["model"] = model
        cold_prompt = build_cold_prompt(run_id, "long", args.cold_lines)
        short_prompt = build_cold_prompt(run_id, "short", args.short_lines)
        resident_prompts = [build_resident_prompt(run_id, i) for i in range(args.residents)]

        pure_p_rec: Optional[StreamRecord] = None
        if args.mode in ("all", "pd"):
            before = wait_idle_metrics(url, needed_slots=args.residents + 1)
            pure_p_payload = build_payload(
                model, cold_prompt, args.cold_max_tokens, args.seed, f"pure-p-{uuid.uuid4().hex}"
            )
            pure_p_rec = stream_chat(url, "pure_p", pure_p_payload, args.timeout)
            finish_arm(url, before, [pure_p_rec])
            pure_d_recs = run_pure_d(
                url,
                model,
                resident_prompts,
                args.decode_max_tokens,
                args.seed,
                args.ready_events,
                args.timeout,
                args.allow_short_decode,
            )
            mixed_p_rec, mixed_d_recs = run_mixed_pd(
                url,
                model,
                resident_prompts,
                cold_prompt,
                args.decode_max_tokens,
                args.cold_max_tokens,
                args.seed,
                args.ready_events,
                args.timeout,
                args.allow_short_decode,
            )
            receipt["pd_retention"] = compute_pd_retention(
                pure_p_rec,
                pure_d_recs,
                mixed_p_rec,
                mixed_d_recs,
                ready_events=args.ready_events,
                min_overlap_s=args.min_overlap_s,
            )

        if args.mode in ("all", "issue90"):
            i90_rec: Dict[str, Any] = {"solo_long": None, "solo_short": None, "trials": []}
            receipt["issue90_no_writer"] = i90_rec
            run_issue90_arm(
                url,
                model,
                cold_prompt,
                short_prompt,
                args.cold_max_tokens,
                args.short_max_tokens,
                args.seed,
                args.offsets,
                args.timeout,
                solo_long=pure_p_rec,
                out_record=i90_rec,
            )

            # Keep the measured offsets in the receipt even when the run is rejected.
            check_send_drift(i90_rec["trials"], args.max_send_drift_ms)

        receipt["valid"] = True
    except Exception as exc:
        receipt["error"] = _format_exc(exc)
        receipt["valid"] = False

    print(format_summary_table(receipt), flush=True)

    write_failed = False
    if args.output_json and output_path_ok:
        try:
            with open(args.output_json, "w", encoding="utf-8") as fh:
                json.dump(receipt, fh, indent=2)
        except OSError as exc:
            write_failed = True
            print(f"ERROR: failed to write --output-json {args.output_json}: {exc}", file=sys.stderr, flush=True)

    return 0 if (receipt["valid"] and not write_failed) else 1


if __name__ == "__main__":
    raise SystemExit(main())
