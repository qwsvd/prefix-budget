import json
import unittest
import urllib.error
from unittest.mock import patch

from cachelab.mixed_serving import run_burst, summarize, workload


class MixedServingTests(unittest.TestCase):
    def test_same_short_arrivals(self):
        ids = list(range(10))
        control = workload(ids, 7, False, 16384)
        mixed = workload(ids, 7, True, 16384)
        self.assertEqual(control, mixed[: len(control)])
        self.assertEqual(len(mixed) - len(control), 8)

    def test_invalid_token_accounting_and_http_failure_are_counted(self):
        class Stream(list):
            def __enter__(self):
                return iter(self)

            def __exit__(self, *args):
                return False

        def response(base, path, body):
            n = len(body["prompt"])
            if n == 3:
                raise urllib.error.URLError("simulated refusal")
            usage = {"prompt_tokens": n, "completion_tokens": 32 if n == 1 else 31}
            event = {
                "choices": [{"text": "answer", "finish_reason": "length"}],
                "usage": usage,
            }
            return Stream([f"data: {json.dumps(event)}\n".encode(), b"data: [DONE]\n"])

        arrivals = [
            ("short", i, 0, list(range(n)), 32) for i, n in enumerate((1, 2, 3))
        ]
        with patch("cachelab.mixed_serving.post", response):
            rows = run_burst("http://127.0.0.1", "example", arrivals)
        self.assertEqual([r["status"] for r in rows], ["completed", "failed", "failed"])
        summary = summarize(rows)["short"]
        self.assertEqual(summary["offered"], 3)
        self.assertEqual(summary["completed"], 1)
        self.assertEqual(summary["met_deadline"], 1)

    def test_dispatch_lag_consumes_deadline_budget(self):
        row = {
            "kind": "short",
            "status": "completed",
            "first_visible_ms": 90,
            "from_arrival_first_visible_ms": 520,
            "dispatch_lag_ms": 430,
        }
        summary = summarize([row], 500)["short"]
        self.assertEqual(summary["first_visible_p95_ms"], 90)
        self.assertEqual(summary["from_arrival_first_visible_p95_ms"], 520)
        self.assertEqual(summary["met_deadline"], 0)

    def test_priority_can_be_explicitly_zero(self):
        payloads = []

        class Stream(list):
            def __enter__(self):
                return iter(self)

            def __exit__(self, *args):
                return False

        def response(base, path, body):
            payloads.append(body)
            usage = {"prompt_tokens": 2, "completion_tokens": 8}
            event = {
                "choices": [{"text": "answer", "finish_reason": "length"}],
                "usage": usage,
            }
            return Stream([f"data: {json.dumps(event)}\n".encode(), b"data: [DONE]\n"])

        arrivals = [("short", 0, 0, [1, 2], 8), ("long", 1, 0, [1, 2], 8)]
        with patch("cachelab.mixed_serving.post", response):
            rows = run_burst(
                "http://127.0.0.1", "example", arrivals, {"short": -1, "long": 0}
            )
            before = run_burst("http://127.0.0.1", "example", arrivals)
        self.assertEqual([r["priority"] for r in rows], [-1, 0])
        self.assertCountEqual([body["priority"] for body in payloads[:2]], [-1, 0])
        self.assertTrue(all("priority" not in r for r in before))
        self.assertTrue(all("priority" not in body for body in payloads[2:]))
