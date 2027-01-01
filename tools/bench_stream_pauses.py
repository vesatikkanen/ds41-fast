#!/usr/bin/env python3
"""Measure streaming stalls during cold prefill on an isolated server with 12+ slots."""
import concurrent.futures as futures
import hashlib
import math
import threading
import argparse
import json
import time

from bench_http import check, metrics, prepare, stream


def options():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, required=True,
                        help="port of an isolated ds41-serve on 127.0.0.1")
    parser.add_argument("--model", default="deepseek-v4.1-flash")
    parser.add_argument("--case", choices=["S", "A", "B", "C", "D"], help="only run one arrival pattern")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("invalid port")
    return args


def resident(key, i):
    return (f"Synthetic series {key}, case {i}. Write a detailed, numbered guide of at least 1800 words "
            "covering crop rotation and soil biology. Discuss a different example for each season, "
            "several soil types, plants, climate zones, and the reasons to change a planting schedule. "
            "Begin directly with the first section. No introductory remarks.")


def cold(key, index, rows):
    label = f"ORCHID-{key}{index}-417"
    prompt = f"The only reference code for this fixture is {label}. Remember it.\n"
    prompt += "".join(f"Task {i}: inspect module {i%237}, verify its expected value {i*31%997}.\n" for i in range(rows))
    return prompt+"Return just the reference code from the first line.", label


def summarize(residents, fresh):
    start = min(row["start"] for row in fresh)
    origin = min(row["start"] for row in residents)
    last = min(row["marks"][-1] for row in residents)
    ready = max(row["marks"][0] for row in fresh)
    end = min(last, ready)
    check(end - start > 0.3, "insufficient overlap")
    gaps = []
    for row in residents:
        times = row["marks"]
        # Count a boundary-crossing pause in full, even if the next text
        # arrives after the new request already has its first token.
        sample = [(b - a) * 1000 for a, b in zip(times, times[1:]) if a < end and b > start]
        check(sample, "stream has no overlapping gaps")
        gaps.extend(sample)
    gaps.sort()
    rows = residents + fresh
    duration = max(r["end"] for r in rows) - min(r["start"] for r in rows)
    digests = [hashlib.sha256(r["text"].encode()).hexdigest() for r in rows]
    return dict(p95_ms=round(gaps[math.ceil(0.95 * len(gaps)) - 1], 2),
                max_ms=round(gaps[-1], 2), gaps=len(gaps), truncated=last < ready,
                arrival_start_s=[round(r["start"] - origin, 6) for r in fresh],
                first_s=[round(r["marks"][0] - r["start"], 3) for r in fresh],
                input_tokens=[r["prompt"] for r in fresh],
                cached=[r["cached"] for r in fresh],
                output_tokens=[r["tokens"] for r in rows],
                tokens_per_s=round(sum(r["tokens"] for r in rows) / duration, 3),
                digest=hashlib.sha256("".join(digests).encode()).hexdigest())


def wait_for_residents(signals, jobs):
    deadline = time.monotonic() + 45
    while True:
        pending = next((s for s in signals if not s.is_set()), None)
        for i, (signal, job) in enumerate(zip(signals, jobs)):
            if job.done():
                job.result()  # Propagate the underlying stream error.
                check(signal.is_set(), f"resident {i} finished before the ready barrier")
        if pending is None:
            return
        remaining = deadline - time.monotonic()
        check(remaining > 0, "original stream not ready")
        pending.wait(min(remaining, 0.05))


def run(args, key, n, lengths, stagger):
    before = metrics(args.port)
    check(before["slots_total"] >= n + len(lengths), "insufficient slots")
    cap = 192 if key in ("S", "D") else 384
    pending = [cold(key, i, length) for i, length in enumerate(lengths)]
    payloads = [prepare(args, prompt, 32) for prompt, _ in pending]
    arrival_gate = threading.Barrier(len(payloads), timeout=20)
    barrier = threading.Barrier(n, timeout=20)
    signals = [threading.Event() for _ in range(n)]

    def generate(i):
        payload = prepare(args, resident(key, i), cap)
        barrier.wait()
        if stagger:
            time.sleep(i * stagger)
        return stream(args, payload, ready=signals[i])

    with futures.ThreadPoolExecutor(n + len(lengths)) as pool:
        jobs = [pool.submit(generate, i) for i in range(n)]
        wait_for_residents(signals, jobs)
        arrivals = [pool.submit(stream, args, body, gate=arrival_gate) for body in payloads]
        residents = [job.result() for job in jobs]
        fresh = [job.result() for job in arrivals]
    after = metrics(args.port)
    check(after["emitted_tokens_total"] - before["emitted_tokens_total"] ==
          sum(r["tokens"] for r in residents + fresh), "unexpected work during trial")
    check(all(r["tokens"] == cap for r in residents), "short generation")
    for row, (_, label) in zip(fresh, pending):
        check(row["prompt"] > 10000 and row["cached"] == 0, "expected cold prompt")
        check(row["text"].strip() == label, "failed recall")
    report = summarize(residents, fresh)
    replay = stream(args, payloads[0])
    check(replay["text"] == fresh[0]["text"], "replay answer changed")
    return dict(case=key, streams=n, replay_cached=replay["cached"], **report)


def main(args):
    metrics(args.port)
    for prompt, limit in [("Return only the number that equals 419 plus 2.", 16),
                          ("Give ten examples of migratory birds and their nesting locations.", 96)]:
        stream(args, prepare(args, prompt, limit))
    for shape in [("S", 8, [870], 0), ("A", 8, [7800], 0), ("B", 8, [3900, 3900], 0),
                  ("C", 10, [3900, 3900], 0.045), ("D", 8, [890], 0)]:
        if args.case is None or shape[0] == args.case:
            print(json.dumps(run(args, *shape)), flush=True)


if __name__ == "__main__":
    main(options())
