"""Run with python3 tools/test_vision_cache.py. No model or network required."""

import contextlib
import io
import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import bench_vision_cache as bench


def metrics(encoded=0, cached=0, skipped=0, evictions=0):
    values = {"ds41_vision_cache_images": 0, "ds41_vision_cache_evictions_total": evictions,
              "ds41_vision_cache_bytes": 0}
    for kind, count in dict(encoded=encoded, cached=cached, skipped=skipped).items():
        values[f'ds41_vision_images_total{{result="{kind}"}}'] = count
    return values


class VisionTest(unittest.TestCase):
    def test_two_passes(self):
        sent = []
        cold = metrics(encoded=32)
        replay = metrics(encoded=52, cached=12, evictions=20)
        with patch.object(bench, "metrics", side_effect=[metrics(), cold, cold, replay]), \
             patch.object(bench.http.client, "HTTPConnection") as client, \
             contextlib.redirect_stdout(io.StringIO()) as output:
            response = client.return_value.getresponse.return_value
            response.status = 200
            response.read.return_value = b'{"choices":[{"message":{"content":"RED"}}]}'
            bench.main(SimpleNamespace(port=1, model="fixture"))
            for call in client.return_value.request.call_args_list:
                sent.append(json.loads(call.args[2])["messages"][0]["content"])
        self.assertEqual(len(sent), 8)
        self.assertEqual(len({parts[0]["text"] for parts in sent}), 8)
        self.assertEqual(len({p["image_url"]["url"] for parts in sent for p in parts[1:]}), 32)
        for first, second in zip(sent[:4], sent[4:]):
            self.assertEqual(len(first), 9)
            self.assertEqual(first[1:], second[1:])
        rows = [json.loads(line) for line in output.getvalue().splitlines()]
        self.assertEqual([r["phase"] for r in rows], ["cold", "replay"])
        self.assertEqual([rows[1][k] for k in ("cached", "encoded", "evictions")], [12, 20, 20])

    def test_invalid_passes(self):
        for after, cold, reason in [(metrics(31, 0, 1), False, "prefix reuse"),
                                    (metrics(31), False, "counter mismatch"),
                                    (metrics(31, 1), True, "first pass")]:
            with self.subTest(after=after), self.assertRaisesRegex(RuntimeError, reason):
                bench.summarize(metrics(), after, cold)
        with self.assertRaisesRegex(RuntimeError, "reset"):
            bench.summarize(metrics(evictions=2), metrics(32), False)

    def test_incorrect_answer(self):
        with patch.object(bench.http.client, "HTTPConnection") as client:
            response = client.return_value.getresponse.return_value
            response.status = 200
            response.read.return_value = b'{"choices":[{"message":{"content":"NOT RED"}}]}'
            with self.assertRaisesRegex(RuntimeError, "color"):
                bench.batch(SimpleNamespace(port=1, model="fixture"), [], 0, 0)


if __name__ == "__main__":
    unittest.main()
