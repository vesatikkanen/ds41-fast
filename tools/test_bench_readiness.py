"""Synthetic checks for benchmark isolation and early completion."""
import concurrent.futures as futures
import io
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import bench_full_suite as suite
import bench_http
import bench_pd_retention as pd
import bench_stream_pauses as pauses
import bench_vision_cache as vision


class Readiness(unittest.TestCase):
    idle = dict(active_slots=0, queue_depth=0, numerical_faults_total=0, slots_total=16)

    def test_required_metrics(self):
        for key in self.idle:
            values = self.idle.copy()
            del values[key]
            with patch.object(pd, "fetch_metrics", return_value=values):
                with self.assertRaisesRegex(pd.BenchmarkError, key):
                    pd.wait_idle_metrics(None, 1)
        with patch.object(pd, "fetch_metrics", return_value=self.idle):
            self.assertEqual(pd.wait_idle_metrics(None, 16), self.idle)
            with self.assertRaisesRegex(pd.BenchmarkError, "insufficient"):
                pd.wait_idle_metrics(None, 17)

    def test_busy_gauges(self):
        for key in ("scoring_active", "scoring_queued", "waitlist_requests", "active_slots", "queue_depth"):
            values = dict(self.idle, **{key: 1})
            with patch.object(pd, "fetch_metrics", return_value=values):
                with self.assertRaisesRegex(pd.BenchmarkError, key):
                    pd.wait_idle_metrics(None, timeout=0)
            for module in (bench_http, vision):
                with patch("http.client.HTTPConnection") as conn:
                    response = io.BytesIO("".join(f"ds41_{k} {v}\n" for k, v in values.items()).encode())
                    response.status = 200
                    conn.return_value.getresponse.return_value = response
                    with self.assertRaisesRegex(RuntimeError, key):
                        module.metrics(1)

    def test_stable_idle_restarts_after_scoring(self):
        idle = {"ds41_active_slots": 0}
        for key in ("ds41_waitlist_requests", "ds41_scoring_active", "ds41_scoring_queued"):
            samples = iter([idle, dict(idle, **{key: 1}), idle, idle])
            client = SimpleNamespace(get_metrics=lambda: next(samples))
            result = suite._wait_stable_idle_metrics(client, poll_interval_s=0)
            self.assertTrue(result[0])
            self.assertIsNone(next(samples, None))

    def test_counter_integrity(self):
        before = dict(emitted_tokens_total=100)
        rows = [SimpleNamespace(completion_tokens=2), SimpleNamespace(completion_tokens=3)]
        with patch.object(pd, "wait_idle_metrics", return_value=dict(emitted_tokens_total=105)):
            pd.finish_arm(None, before, rows)
        for after in ({}, dict(emitted_tokens_total=3), dict(emitted_tokens_total=106)):
            with patch.object(pd, "wait_idle_metrics", return_value=after):
                with self.assertRaises(pd.BenchmarkError):
                    pd.finish_arm(None, before, rows)

    def test_finished_before_ready(self):
        job = futures.Future()
        job.set_result(None)
        signal = threading.Event()
        with patch.object(signal, "wait", side_effect=AssertionError("unnecessary wait")):
            with self.assertRaisesRegex(pd.BenchmarkError, "resident 0 finished"):
                pd.wait_for_ready_signals([signal], [job], 10)
            with self.assertRaisesRegex(RuntimeError, "resident 0 finished"):
                pauses.wait_for_residents([signal], [job])
