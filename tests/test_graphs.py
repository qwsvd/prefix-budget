import json
import unittest
from pathlib import Path


class GraphArchive(unittest.TestCase):
    def test_replays_account_for_every_generated_token(self):
        for name in ("graphs", "graphs-long"):
            data = json.loads(Path("docs", name + ".json").read_text())
            for mode in ("graph", "eager"):
                cold = data["cold"][mode]
                self.assertEqual(cold["captures"], 4 if mode == "graph" else 0)
                self.assertEqual(len(data["runs"][mode]), 4)
                for trial in [cold, *data["runs"][mode]]:
                    tokens = [r["tokens"] for r in trial["requests"]]
                    self.assertEqual(tokens, data["reference"])
                    if trial is not cold:
                        self.assertEqual(trial["captures"], 0)
                    counts = trial["replays"]
                    if mode == "graph":
                        self.assertEqual(
                            sum(counts.values()), len(trial["worker_ms"]["decode"])
                        )
                        self.assertEqual(
                            sum(int(k) * v for k, v in counts.items()),
                            sum(len(t) - 1 for t in tokens),
                        )
                    else:
                        self.assertFalse(counts)

    def test_ragged_replay_archive(self):
        data = json.loads(Path("docs/graphs-check.json").read_text())
        self.assertGreater(data["page_reuses"], 0)
        self.assertEqual(data["captures"], len(data["replays"]))
        self.assertEqual(sum(data["replays"].values()), len(data["cases"]))
        for case in data["cases"]:
            self.assertEqual(len(case["lengths"]), len(case["tokens"]))
