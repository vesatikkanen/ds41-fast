import json
import types
import unittest
from unittest.mock import patch

import bench_vision_interference as bench


def metrics(encoded, tokens):
    return dict(ds41_slots_total=8, ds41_vision_cache_images=0, ds41_emitted_tokens_total=tokens,
                **{f'ds41_vision_images_total{{result="{k}"}}': n
                   for k, n in [("encoded", encoded), ("skipped", 0), ("cached", 0)]})


class VisionInterference(unittest.TestCase):
    def setUp(self):
        self.args = types.SimpleNamespace(images=2, residents=2, tokens=512, port=1, model="fixture")
        self.image = dict(text="RED", start=2, end=4, marks=[3], prompt=2400, tokens=2, cached=0)
        self.text = dict(text="fixture", start=0, end=5, marks=[1, 2.5, 4], prompt=60, tokens=512, cached=0)

    def test_idle_and_mixed(self):
        def fake(args, payload, ready=None, gate=None):
            if ready is None:
                self.assertEqual(len(json.loads(payload)["messages"][0]["content"]), 3)
                return self.image
            gate.wait()
            ready.set()
            return self.text

        for n in (0, 2):
            self.args.residents = n
            with patch.object(bench, "stream", fake), patch.object(bench, "metrics", side_effect=[
                    metrics(0, 0), metrics(2, 512 * n + 2)]):
                out = bench.run(self.args)
            self.assertEqual(out["image_first_ms"], 1000)
            self.assertNotIn("fixture", json.dumps(out))
            if n:
                self.assertEqual((out["text_gap_max_ms"], out["text_gaps"]), (1500, 4))
            else:
                self.assertNotIn("text_gap_max_ms", out)

    def test_bad_samples(self):
        for image, text, after in [
                (dict(self.image, text="BLUE"), self.text, metrics(2, 1026)),
                (dict(self.image, cached=3), self.text, metrics(2, 1026)),
                (self.image, dict(self.text, marks=[1, 2.5]), metrics(2, 1026)),
                (self.image, self.text, metrics(1, 1026)),
                (self.image, self.text, metrics(2, 1027))]:
            with self.assertRaises(RuntimeError):
                bench.report(metrics(0, 0), after, [text] * 2, image, self.args)

    def test_unique_large_batch(self):
        self.assertEqual(len({bench.panel(i)["image_url"]["url"] for i in range(43)}), 43)
