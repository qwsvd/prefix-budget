import json
import time
import unittest
from pathlib import Path

from cachelab.external import parse_stream


class External(unittest.TestCase):
    def test_chunks_and_usage(self):
        events = [
            {"choices": [{"text": "hello"}]},
            {"choices": [{"text": " world", "finish_reason": "length"}]},
            {"choices": [], "usage": {"completion_tokens": 2}},
        ]
        lines = [b": keepalive"] + [b"data: " + json.dumps(e).encode() for e in events]
        with self.assertRaises(ValueError):
            parse_stream(lines, time.perf_counter())
        row = parse_stream(lines + [b"data: [DONE]"], time.perf_counter())
        self.assertEqual(row["text"], "hello world")
        self.assertEqual(row["usage"]["completion_tokens"], 2)

    def test_independent_reference(self):
        report = json.loads(Path("docs/reference.json").read_text(encoding="utf8"))
        self.assertEqual(
            set(report["runs"]), {"transformers", "serial", "paged", "paged_cache"}
        )
        for mode, runs in report["runs"].items():
            self.assertEqual(len(runs), 4)
            for run in runs:
                for case, row in zip(report["cases"], run["requests"], strict=True):
                    self.assertEqual(row["tokens"], case["output_ids"])
                    self.assertEqual(row["input_tokens"], len(case["input_ids"]))
                    if mode != "paged_cache":
                        self.assertEqual(row["reused"], 0)
