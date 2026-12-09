import json
import unittest
from pathlib import Path

from cachelab.queue_policy import evaluate


class Policy(unittest.TestCase):
    def test_holdout_cannot_change_selection(self):
        data = json.loads(Path("docs/overload.json").read_text())
        self.assertEqual(evaluate(data, 400, 0)["selected_queue_ms"], 0)
        before = evaluate(data, 400, 100)["selected_queue_ms"]
        self.assertEqual(before, 200)
        data["runs"]["200"][2:] = [[{"status": 503}] * 24] * 2
        result = evaluate(data, 400, 50)
        self.assertEqual(result["selected_queue_ms"], before)
        self.assertFalse(result["test_cap_met"])
        self.assertEqual(result["test"]["200"]["on_time"], 0)

    def test_no_feasible_policy_and_missing_data(self):
        rows = [[{"status": 503}] * 24] * 4
        data = {"interval_ms": 45, "runs": {"0": rows}}
        self.assertIsNone(evaluate(data, 400, 10)["selected_queue_ms"])
        rows.pop()
        with self.assertRaises(ValueError):
            evaluate(data, 400, 10)

    def test_archived_tokens(self):
        for name in ("load-95", "load-65", "overload"):
            data = json.loads(Path("docs", name + ".json").read_text())
            evaluate(data, 400, 10)
            for trials in data["runs"].values():
                for trial in trials:
                    for i, row in enumerate(trial):
                        if row["status"] == 200:
                            self.assertEqual(row["tokens"], data["reference"][i % 8])
