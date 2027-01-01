"""Compare a cold image batch alone or during sustained text generation.

Use a fresh, isolated vision server for each run. Only loopback is supported.
"""
import argparse
import concurrent.futures as futures
import json
import threading

from bench_http import check, prepare, stream
from bench_stream_pauses import resident, summarize, wait_for_residents
from bench_vision_cache import metrics, panel


def image_payload(args):
    content = [{"type": "text", "text": "Which color dominates all panels? Reply only RED, GREEN or BLUE."}]
    content.extend(panel(i) for i in range(args.images))
    return prepare(args, content, 16)


def report(before, after, residents, image, args):
    check(image["text"].strip().upper().removesuffix(".") == "RED", "incorrect image answer")
    check(len(residents) == args.residents, "resident count mismatch")
    check(all(r["tokens"] == args.tokens for r in residents), "short text stream")
    check(all(r["cached"] == 0 for r in residents + [image]), "prompt reuse")
    for kind in ("encoded", "cached", "skipped"):
        key = f'ds41_vision_images_total{{result="{kind}"}}'
        expected = args.images if kind == "encoded" else 0
        check(after[key] - before[key] == expected, f"unexpected {kind} image count")
    emitted = after["ds41_emitted_tokens_total"] - before["ds41_emitted_tokens_total"]
    check(emitted == sum(r["tokens"] for r in residents + [image]), "unexpected generation")
    result = dict(images=args.images, residents=args.residents, image_prompt_tokens=image["prompt"],
                  image_first_ms=round((image["marks"][0] - image["start"]) * 1000, 2))
    if residents:
        gaps = summarize(residents, [image])
        check(not gaps["truncated"], "text ended before image first text, raise --tokens")
        result.update(text_gap_p95_ms=gaps["p95_ms"], text_gap_max_ms=gaps["max_ms"],
                      text_gaps=gaps["gaps"], digest=gaps["digest"])
    return result


def run(args):
    # Generate and serialize every image before any stream starts.
    payload = image_payload(args)
    bodies = [prepare(args, resident("vision", i), args.tokens) for i in range(args.residents)]
    before = metrics(args.port)
    check(before["ds41_slots_total"] > args.residents, "insufficient slots")
    check(before["ds41_vision_cache_images"] == 0, "start with an empty image cache")
    if not bodies:
        image = stream(args, payload)
        return report(before, metrics(args.port), [], image, args)
    gate = threading.Barrier(len(bodies), timeout=20)
    signals = [threading.Event() for _ in bodies]
    with futures.ThreadPoolExecutor(len(bodies)) as pool:
        jobs = [pool.submit(stream, args, body, signal, gate) for body, signal in zip(bodies, signals)]
        wait_for_residents(signals, jobs)
        image = stream(args, payload)
        rows = [job.result() for job in jobs]
    return report(before, metrics(args.port), rows, image, args)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--model", default="deepseek-v4.1-flash")
    parser.add_argument("--images", type=int, default=8)
    parser.add_argument("--residents", type=int, default=4, help="use zero for the idle baseline")
    parser.add_argument("--tokens", type=int, default=512)
    args = parser.parse_args()
    if not (1 <= args.port <= 65535 and 1 <= args.images <= 64 and
            0 <= args.residents < 128 and 16 <= args.tokens <= 8192):
        parser.error("require a valid port, 1–64 images, 0–127 residents and 16–8192 output tokens")
    print(json.dumps(run(args)))
