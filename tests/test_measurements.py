import json
import math
import statistics
import unittest
from pathlib import Path


def read(name):
    return json.loads(Path("docs", name + ".json").read_text(encoding="utf8"))


class Measurements(unittest.TestCase):
    def test_native_archive(self):
        native = read("native")
        replay = read("report")
        expected = {
            (name, r["policy"], r["blocks"], r["delay"]): r
            for name, d in replay.items()
            for r in d["runs"]
        }
        self.assertEqual(
            native["comparisons"], sum(r["requests"] for r in native["runs"])
        )
        for r in native["runs"]:
            ref = expected.pop((r["trace"], r["policy"], r["blocks"], r["delay"]))
            for key in ["hit_tokens", "evictions", "peak_blocks"]:
                self.assertEqual(r[key], ref[key])
            self.assertLessEqual(r["p50_ns"], r["p99_ns"])
            self.assertAlmostEqual(
                r["speedup"],
                statistics.median(r["python_ns"]) / statistics.median(r["elapsed_ns"]),
            )
        self.assertFalse(expected)

    def test_gpu_archives(self):
        for name in ["gpu", "gpu-tool"]:
            report = read(name)
            self.assertTrue(report["online_admission"])
            for mode, runs in report["runs"].items():
                self.assertEqual(len(runs), 4)
                self.assertEqual(
                    report["median_ms"][mode], statistics.median(r["ms"] for r in runs)
                )
                for r in runs:
                    self.assertEqual(len(r["request_ms"]), report["requests"])
                    self.assertTrue(
                        all(math.isfinite(x) and x > 0 for x in r["request_ms"])
                    )
                    self.assertGreaterEqual(r["ms"], sum(r["request_ms"]))
                    self.assertEqual(r["top1_matches"], report["requests"])
                    self.assertLessEqual(r["max_abs_error"], 0.01)
                    self.assertGreater(r["peak_allocated_bytes"], 0)
                    self.assertLessEqual(r["reused"], report["input_tokens"])
