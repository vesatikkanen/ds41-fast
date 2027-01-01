#!/usr/bin/env python3
"""Checks WebP pictures on a running server: python3 tests/live_webp.py http://127.0.0.1:8199

A lossy, a lossless and a transparent WebP file must get the same answer as a PNG file with the same pixels. Needs Pillow with WebP.
"""
import base64
import io
import json
import sys
import urllib.request

from PIL import Image, ImageDraw

URL = sys.argv[1].rstrip("/") if len(sys.argv) > 1 else "http://127.0.0.1:8199"


def picture():
    img = Image.linear_gradient("L").resize((640, 448)).convert("RGBA")
    draw = ImageDraw.Draw(img)
    draw.ellipse((60, 60, 260, 260), fill=(220, 30, 30, 255))
    draw.rectangle((330, 120, 560, 330), fill=(30, 60, 210, 255))
    draw.polygon([(200, 420), (300, 280), (400, 420)], fill=(30, 170, 60, 255))
    draw.text((350, 60), "SPARK 42", fill=(255, 220, 0, 255), font_size=48)
    return img


def file(img, **options):
    out = io.BytesIO()
    img.save(out, **options)
    return out.getvalue()


def ask(raw, kind):
    url = f"data:image/{kind};base64," + base64.b64encode(raw).decode()
    body = {"messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": url}},
                {"type": "text", "text": "Name every shape with its color and place, and read the text. Then describe the background."}]}],
            "max_tokens": 300, "temperature": 0, "reasoning_effort": "none"}
    req = urllib.request.Request(URL + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    answer = json.load(urllib.request.urlopen(req, timeout=600))
    return answer["choices"][0]["message"]["content"], answer["usage"]["prompt_tokens"]


opaque, see_through = picture().convert("RGB"), picture()
see_through.putalpha(Image.radial_gradient("L").resize(see_through.size))
failed = 0
for name, raw in [("lossy", file(opaque, format="WEBP", quality=80)),
                  ("lossless", file(opaque, format="WEBP", lossless=True)),
                  ("alpha", file(see_through, format="WEBP", quality=80))]:
    decoded = Image.open(io.BytesIO(raw))
    assert decoded.format == "WEBP" and (decoded.mode == "RGBA") == (name == "alpha")
    webp, png = ask(raw, "webp"), ask(file(decoded.convert("RGB"), format="PNG"), "png")
    failed += webp != png
    print(("ok    " if webp == png else "FAIL  ") + f"{name}: {webp[0]!r}" + ("" if webp == png else f"\n      PNG: {png[0]!r}"), flush=True)
print("FAILED: " + str(failed) if failed else "ALL PASS (read the answers once: they must fit a red circle, a blue rectangle, a green triangle and SPARK 42)")
sys.exit(bool(failed))
