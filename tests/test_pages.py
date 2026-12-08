import json
import unittest
from pathlib import Path


class PageReports(unittest.TestCase):
    def test_fusion(self):
        import statistics

        for name in ("fusion-short", "fusion-long"):
            report = json.loads(Path("docs", name + ".json").read_text())
            self.assertEqual(set(report["runs"]), {"separate", "fused"})
            self.check_runs(report)
        runs = json.loads(Path("docs/kernels.json").read_text())["runs"]
        self.assertEqual(
            {(r["batch"], r["length"]) for r in runs},
            {(b, n) for b in (1, 4, 8) for n in (16, 128, 512, 1024)},
        )
        for row in runs:
            samples = row["samples_us"]
            self.assertAlmostEqual(
                row["speedup"],
                statistics.median(samples["separate"])
                / statistics.median(samples["fused"]),
            )

    def test_reuse_and_generation(self):
        for name in ("pages.json", "pages-long.json"):
            with self.subTest(report=name):
                self.check_runs(json.loads(Path("docs", name).read_text()))

    def check_runs(self, report):
        for mode, runs in report["runs"].items():
            self.assertEqual(len(runs), 4)
            for run in runs:
                self.assertEqual(
                    [r["tokens"] for r in run["requests"]], report["reference"]
                )
                self.assertGreater(run["peak_bytes"], run["decode_bytes"])
                if mode == "paged":
                    self.assertGreater(run["reuses"], 0)

    def test_boundary_archive(self):
        check = json.loads(Path("docs/page-check.json").read_text())
        self.assertTrue({1, 15, 16, 17, 1024}.issubset(check["lengths"]))
        self.assertEqual(len(check["results"]), 8)
        for r in check["results"]:
            self.assertLess(r["max_abs"], 2e-5)
