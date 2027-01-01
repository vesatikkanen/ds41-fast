"""Measure image feature reuse on a fresh, isolated, vision-enabled ds41-serve.

Run once per cache size. Only the loopback server is contacted. The benchmark
generates 32 PNGs in memory and sends eight requests across two passes.
"""

import argparse
import base64
import http.client
import json
import struct
import time
import zlib


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def metrics(port):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        conn.request("GET", "/metrics")
        response = conn.getresponse()
        require(response.status == 200, f"metrics HTTP {response.status}")
        values = {}
        for line in response.read().decode().splitlines():
            if line.startswith("ds41_"):
                name, value, *_ = line.split()
                if value.isdecimal():
                    values[name] = int(value)
    finally:
        conn.close()
    for key in ("active_slots", "queue_depth", "waitlist_requests", "scoring_active", "scoring_queued"):
        name = "ds41_" + key
        if key in ("active_slots", "queue_depth"):
            require(name in values, f"missing metric {name}")
        require(values.get(name, 0) == 0, f"engine busy: {name}")
    require("ds41_numerical_faults_total" in values, "missing numerical fault counter")
    require(values["ds41_numerical_faults_total"] == 0, "numerical fault")
    return values


def panel(i):
    def chunk(kind, data):
        return (struct.pack(">I", len(data)) + kind + data
                + struct.pack(">I", zlib.crc32(kind + data)))

    width, height = 1722, 966
    header = struct.pack(">2I5B", width, height, 8, 2, 0, 0, 0)
    pixels = (b"\0" + bytes((220 + i % 36, 7 + i // 36, 21)) * width) * height
    png = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header)
           + chunk(b"IDAT", zlib.compress(pixels, 1)) + chunk(b"IEND", b""))
    url = "data:image/png;base64," + base64.b64encode(png).decode("ascii")
    return {"type": "image_url", "image_url": {"url": url}}


def batch(args, items, rep, index):
    # Change the text ahead of the images while keeping their bytes identical.
    prompt = (f"Trial {rep}-{index}. Which color is dominant in all eight panels? "
              "Answer only RED, BLUE or GREEN.")
    content = [{"type": "text", "text": prompt}] + items
    body = json.dumps(dict(model=args.model, messages=[dict(role="user", content=content)],
                           temperature=0, enable_thinking=False, max_tokens=12, stream=False))
    conn = http.client.HTTPConnection("127.0.0.1", args.port, timeout=180)
    start = time.monotonic()
    try:
        conn.request("POST", "/v1/chat/completions", body, {"Content-Type": "application/json"})
        response = conn.getresponse()
        require(response.status == 200, f"completion HTTP {response.status}")
        result = json.load(response)
        elapsed = time.monotonic() - start
    finally:
        conn.close()
    text = result["choices"][0]["message"]["content"].strip()
    require(text.upper().rstrip(".") == "RED", "unexpected color")
    return elapsed


def summarize(before, after, cold):
    counts = {}
    for kind in ("skipped", "encoded", "cached"):
        key = f'ds41_vision_images_total{{result="{kind}"}}'
        counts[kind] = after[key] - before[key]
    require(sum(counts.values()) == 32 and min(counts.values()) >= 0, "image counter mismatch")
    require(counts["skipped"] == 0, "prefix reuse contaminated feature test")
    require(not cold or counts["encoded"] == 32, "first pass was warm")
    key = "ds41_vision_cache_evictions_total"
    evictions = after[key] - before[key]
    require(evictions >= 0, "eviction counter reset")
    return dict(phase="cold" if cold else "replay", evictions=evictions,
                mib=after["ds41_vision_cache_bytes"] / 1048576, **counts)


def main(args):
    items = [panel(i) for i in range(32)]
    for rep in range(2):
        before = metrics(args.port)
        if rep == 0:
            require(before["ds41_vision_cache_images"] == 0, "start with an empty image cache")
        elapsed = sum(batch(args, items[8 * i:8 * (i + 1)], rep, i) for i in range(4))
        row = summarize(before, metrics(args.port), cold=rep == 0)
        print(json.dumps(dict(seconds=round(elapsed, 3), **row)), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, required=True, help="isolated server port on 127.0.0.1")
    parser.add_argument("--model", default="deepseek-v4.1-flash")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("invalid port")
    main(args)
