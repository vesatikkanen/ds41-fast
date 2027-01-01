"""Loopback HTTP and SSE helpers for isolated synthetic benchmarks."""
import http.client
import json
import time


def check(ok, message):
    if not ok:
        raise RuntimeError(message)


def metrics(port):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        conn.request("GET", "/metrics")
        response = conn.getresponse()
        check(response.status == 200, "cannot read engine counters")
        values = {}
        for line in response.read().decode().splitlines():
            if line.startswith('ds41_prefix_requests_total{outcome="'):
                name, value, *_ = line.split()
                values[name[5:]] = int(value)
            elif line.startswith("ds41_") and "{" not in line:
                name, value, *_ = line.split()
                if value.isdecimal():
                    values[name[5:]] = int(value)
        for key in ("active_slots", "queue_depth", "waitlist_requests", "scoring_active", "scoring_queued"):
            if key in ("active_slots", "queue_depth"):
                check(key in values, f"missing metric {key}")
            check(values.get(key, 0) == 0, f"engine busy: {key}")
        check("numerical_faults_total" in values, "missing numerical fault counter")
        check(values["numerical_faults_total"] == 0, "numerical fault")
        return values
    finally:
        conn.close()


def prepare(args, text, limit):
    messages = [dict(role="user", content=text)]
    body = dict(model=args.model, messages=messages, temperature=0, max_tokens=limit,
                enable_thinking=False, reasoning_effort="none", stream=True,
                stream_options={"include_usage": True},
                chat_template_kwargs={"enable_thinking": False, "thinking": False})
    return json.dumps(body).encode()


def stream(args, payload, ready=None, gate=None):
    conn = http.client.HTTPConnection("127.0.0.1", args.port, timeout=180)
    marks, text, usage = [], [], {}
    try:
        conn.connect()
        conn.putrequest("POST", "/v1/chat/completions")
        conn.putheader("Content-Type", "application/json")
        conn.putheader("Content-Length", str(len(payload)))
        if gate is not None:
            gate.wait()
        start = time.monotonic()
        conn.endheaders(payload)
        response = conn.getresponse()
        check(response.status == 200, f"HTTP {response.status}")
        for line in response:
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                break
            event = json.loads(data)
            check("error" not in event, "stream error")
            usage = event.get("usage") or usage
            for choice in event.get("choices", []):
                delta = choice.get("delta") or {}
                check(not (delta.get("reasoning_content") or delta.get("reasoning")), "thinking on")
                if delta.get("content"):
                    marks.append(time.monotonic())
                    text.append(delta["content"])
                    if ready and len(marks) == 10:
                        ready.set()
                check(not delta.get("tool_calls"), "unexpected tool calls")
        else:
            raise RuntimeError("stream ended without [DONE]")
    finally:
        conn.close()
    check(usage.get("completion_tokens") and marks, "incomplete stream")
    return dict(start=start, end=time.monotonic(), marks=marks, text="".join(text),
                tokens=usage["completion_tokens"],
                prompt=usage["prompt_tokens"], cached=usage["prompt_tokens_details"]["cached_tokens"])
