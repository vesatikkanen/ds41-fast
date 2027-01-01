#!/usr/bin/env python3
"""Run shell test commands in parallel with clean buffered output.

Reads one shell command per line from stdin (when --stdin is passed) or treats
each positional argument as a command to execute via /bin/sh -c.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import os
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from typing import List


@dataclass
class TestResult:
    index: int
    cmd: str
    rc: int
    elapsed: float
    output: str


def _run_one(index: int, cmd: str) -> TestResult:
    t0 = time.monotonic()
    proc = subprocess.run(
        cmd,
        shell=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        errors="replace",
    )
    elapsed = time.monotonic() - t0
    return TestResult(index=index, cmd=cmd, rc=proc.returncode, elapsed=elapsed, output=proc.stdout)


def parse_commands(lines: List[str]) -> List[str]:
    cmds: List[str] = []
    for raw in lines:
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        cmds.append(line)
    return cmds


def run_all(cmds: List[str], jobs: int, fail_fast: bool = False, stream=None) -> int:
    if stream is None:
        stream = sys.stdout
    if jobs < 1:
        jobs = 1
    if not cmds:
        print("run_tests_parallel: error: no commands to run", file=stream, flush=True)
        return 2

    t_start = time.monotonic()
    results: List[TestResult] = []
    failures: List[TestResult] = []
    lock = threading.Lock()
    stop_event = threading.Event()

    def worker(idx: int, cmd: str) -> TestResult | None:
        if stop_event.is_set():
            return None
        with lock:
            if stop_event.is_set():
                return None
            print(f"[START] {cmd}", file=stream, flush=True)
        res = _run_one(idx, cmd)
        with lock:
            results.append(res)
            if res.rc == 0:
                print(f"[PASS] ({res.elapsed:5.2f}s) {res.cmd}", file=stream, flush=True)
            else:
                failures.append(res)
                if fail_fast:
                    stop_event.set()
                print(f"[FAIL rc={res.rc}] ({res.elapsed:5.2f}s) {res.cmd}", file=stream, flush=True)
            if res.output:
                stream.write(res.output)
                if not res.output.endswith("\n"):
                    stream.write("\n")
                stream.flush()
        return res

    pool = concurrent.futures.ThreadPoolExecutor(max_workers=jobs)
    try:
        futs = [pool.submit(worker, i, cmd) for i, cmd in enumerate(cmds)]
        for fut in concurrent.futures.as_completed(futs):
            fut.result()
    except KeyboardInterrupt:
        stop_event.set()
        pool.shutdown(wait=False, cancel_futures=True)
        raise
    finally:
        pool.shutdown(wait=True, cancel_futures=True)

    wall = time.monotonic() - t_start
    cpu_sum = sum(r.elapsed for r in results)
    passed = len(results) - len(failures)
    skipped = len(cmds) - len(results)

    print(
        f"\nrun_tests_parallel: {passed}/{len(cmds)} passed, {len(failures)} failed"
        + (f", {skipped} skipped" if skipped else "")
        + f" | wall={wall:.2f}s sum={cpu_sum:.2f}s jobs={jobs}",
        file=stream,
        flush=True,
    )
    if results:
        slowest = sorted(results, key=lambda r: r.elapsed, reverse=True)[:5]
        print("slowest:", file=stream)
        for r in slowest:
            print(f"  {r.elapsed:6.2f}s  {r.cmd}", file=stream)
    if failures:
        print("FAILED commands:", file=stream)
        for r in sorted(failures, key=lambda x: x.index):
            print(f"  rc={r.rc}  {r.cmd}", file=stream)
        stream.flush()
        return 1
    stream.flush()
    return 0


def main(argv: List[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run test commands in parallel with buffered output.")
    ap.add_argument("-j", "--jobs", type=int, default=os.cpu_count() or 1, help="Parallel worker count")
    ap.add_argument("--stdin", action="store_true", help="Read one shell command per line from stdin")
    ap.add_argument("--fail-fast", action="store_true", help="Stop launching new tests after first failure")
    ap.add_argument("commands", nargs="*", help="Commands to run (when --stdin is not set)")
    args = ap.parse_args(argv)

    cmds = parse_commands(args.commands)
    if args.stdin:
        cmds.extend(parse_commands(sys.stdin.read().splitlines()))
    return run_all(cmds, jobs=args.jobs, fail_fast=args.fail_fast)


if __name__ == "__main__":
    raise SystemExit(main())
