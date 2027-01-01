#!/usr/bin/env python3
"""Measure concurrent suffix edits on an isolated 4+ slot server with long context."""
import concurrent.futures as futures
import hashlib
import math
import statistics
import threading
import argparse
import json

from bench_http import check, metrics, prepare, stream


def options():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, required=True,
                        help="port of an isolated ds41-serve on 127.0.0.1")
    parser.add_argument("--model", default="deepseek-v4.1-flash")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("invalid port")
    return args


def fixture(group, lane, turn):
    key = 8100 + group * 4 + lane
    prefix = f"Background index {key}. For reference only.\n"
    prefix += "".join(f"Task {i}: inspect module {i%237}, verify its expected value {i*31%997}.\n"
                      for i in range(3200 + lane * 4))
    prefix += "\nEnd of index. Follow only the instruction below.\n"
    number = str(517 + group * 40 + turn * 5 + lane)
    tail = " Other records are intentionally blank." * (0, 32, 200, 375)[lane]
    return prefix + f"The assigned lot number is {number}." + tail + " Respond with just the assigned lot number.", number


OUTCOMES = ("exact", "checkpoint", "resume", "miss")


def prefix_delta(before, after):
    keys = {name: f'prefix_requests_total{{outcome="{name}"}}' for name in OUTCOMES}
    if not any(k in before or k in after for k in keys.values()):
        return None  # Engines without the optional prefix statistics API.
    check(all(k in before and k in after for k in keys.values()), "incomplete prefix counters")
    delta = {name: after[k] - before[k] for name, k in keys.items()}
    check(min(delta.values()) >= 0, "prefix counter reset")
    check(sum(delta.values()) == 4, "expected four prefix outcomes per batch")
    return delta


def batch(args, group, turn):
    questions = [fixture(group, i, turn) for i in range(4)]
    before = metrics(args.port)
    check(before["slots_total"] >= 4, "insufficient slots")
    gate = threading.Barrier(4, timeout=15)

    def one(pair):
        prompt, label = pair
        row = stream(args, prepare(args, prompt, 24), gate=gate)
        check(row["text"].strip().rstrip(".") == label, "wrong answer")
        check(50000 <= row["prompt"] <= 60000, "unexpected prompt length")
        check(0 <= row["cached"] <= row["prompt"], "invalid cache count")
        if turn == 0:
            check(row["cached"] == 0, "seed already cached, restart the isolated server")
        return row

    with futures.ThreadPoolExecutor(4) as pool:
        rows = list(pool.map(one, questions))
    after = metrics(args.port)
    check(after["emitted_tokens_total"] - before["emitted_tokens_total"] ==
          sum(r["tokens"] for r in rows), "unexpected work during trial")
    return rows, prefix_delta(before, after)


def summarize(rows):
    times = sorted(r["marks"][0] - r["start"] for r in rows)
    return dict(n=len(times), median_s=round(statistics.median(times), 4),
                p95_s=round(times[math.ceil(0.95 * len(times)) - 1], 4),
                zero_reuse=sum(r["cached"] == 0 for r in rows),
                cached_tokens=sum(r["cached"] for r in rows),
                prompt_tokens=sum(r["prompt"] for r in rows))


def main(args):
    phases = {"seed": [], "edit": [], "revisit": []}
    outcomes = {phase: [] for phase in phases}
    digest = hashlib.sha256()
    for group, turns in [(0, (0, 1, 2)), (1, (0, 1, 2)), (2, (0, 1, 2)), (0, (3,))]:
        for turn in turns:
            rows, counts = batch(args, group, turn)
            phase = ("seed", "edit", "edit", "revisit")[turn]
            phases[phase].extend(rows)
            outcomes[phase].append(counts)
            for r in rows:
                digest.update(hashlib.sha256(r["text"].encode()).digest())
    report = {phase: summarize(rows) for phase, rows in phases.items()}
    for phase, rows in phases.items():
        batches = outcomes[phase]
        # Aggregate counters cannot identify which concurrent lane had a checkpoint.
        if all(b is not None for b in batches):
            report[phase]["prefix_outcomes"] = {k: sum(b[k] for b in batches) for k in OUTCOMES}
        else:
            check(all(b is None for b in batches), "prefix reporting changed during run")
            report[phase]["prefix_outcomes"] = None
        # pool.map preserves lane order in every four-request batch.
        report[phase]["lanes"] = [summarize(rows[i::4]) for i in range(4)]
    edits = report["edit"]
    if edits["zero_reuse"] == edits["n"]:
        report["warning"] = "No edits reused any tokens. This run measures cold prompts."
    return dict(digest=digest.hexdigest(), **report)


if __name__ == "__main__":
    print(json.dumps(main(options())))
