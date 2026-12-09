import json
import statistics
import unittest
from pathlib import Path


class AttentionArchive(unittest.TestCase):
    def test_sweep(self):
        self.check_archive("sdpa", 15)
        self.check_archive("tiled", 18)

    def check_archive(self, name, count):
        runs = json.loads(Path("docs", name + ".json").read_text())["runs"]
        self.assertCountEqual(
            [(r["batch"], r["length"]) for r in runs],
            [(b, n) for b in (1, 4, 8) for n in (16, 128, 512, 1024)],
        )
        for row in runs:
            modes = {"fused", "parallel", "separate", "sdpa_gqa", "sdpa_grouped"}
            if name == "tiled":
                modes.add("tiled")
            self.assertEqual(set(row["samples_us"]), modes)
            self.assertEqual(set(row["max_abs_vs_grouped"]), modes)
            for mode in modes:
                samples = row["samples_us"][mode]
                self.assertEqual(len(samples), count)
                self.assertGreater(min(samples), 0)
                self.assertEqual(statistics.median(samples), row["median_us"][mode])
                self.assertLess(row["max_abs_vs_grouped"][mode], 2e-5)

    def test_tiled_http(self):
        report = json.loads(Path("docs/tiled-http.json").read_text())
        self.assertEqual(set(report["runs"]), {"parallel", "tiled"})
        for trials in report["runs"].values():
            self.assertEqual(len(trials), 4)
            for trial in trials:
                self.assertEqual(
                    [r["tokens"] for r in trial["requests"]], report["reference"]
                )
