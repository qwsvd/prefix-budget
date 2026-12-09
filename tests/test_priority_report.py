import unittest

from cachelab.priority_report import summarize_study


class PriorityReportTests(unittest.TestCase):
    def test_counts_failed_and_rejects_nonmatching_arrivals(self):
        reference = {
            "kind": "short",
            "index": 0,
            "due_ms": 0,
            "input_tokens": 512,
            "prompt_sha256": "same",
            "dispatch_lag_ms": 0,
            "status": "failed",
        }
        selected = {
            **reference,
            "priority": -1,
            "status": "completed",
            "first_visible_ms": 10,
            "from_arrival_first_visible_ms": 10,
            "from_arrival_elapsed_ms": 20,
        }
        runs = [
            {"arm": label, "workload": "mixed", "trial": 0, "requests": [row]}
            for label, row in [("fcfs", reference), ("short_first", selected)]
        ]
        summary = summarize_study([{"runs": runs}])
        self.assertEqual(summary["fcfs"]["mixed"]["short"]["offered"], 1)
        self.assertEqual(summary["fcfs"]["mixed"]["short"]["met_deadline"], 0)
        self.assertEqual(summary["short_first"]["mixed"]["short"]["met_deadline"], 1)
        selected["priority"] = 0
        with self.assertRaisesRegex(ValueError, "Unexpected request priority"):
            summarize_study([{"runs": runs}])
        selected["priority"] = -1
        selected["due_ms"] = 1
        with self.assertRaisesRegex(ValueError, "Request arrivals differ"):
            summarize_study([{"runs": runs}])

    def test_public_reports_are_complete_and_paired(self):
        import json
        from pathlib import Path

        from cachelab.data import HASH

        paths = [
            Path("docs") / name
            for name in (
                "qwen38-priority-fcfs.json",
                "qwen38-priority-priority.json",
                "qwen38-prefill-cap.json",
            )
        ]
        data = [json.loads(path.read_text()) for path in paths]
        self.assertEqual([len(report["runs"]) for report in data], [9, 18, 9])
        self.assertTrue(all(r["trace_sha256"] == HASH["toolagent"] for r in data))
        self.assertEqual(data[2]["prefill_cap"], 832)
        summary = summarize_study(data)
        self.assertEqual(set(summary), {"fcfs", "equal", "short_first", "fcfs_cap"})
        for arm in summary.values():
            self.assertEqual(arm["mixed"]["short"]["offered"], 72)
            self.assertEqual(arm["mixed"]["long"]["offered"], 24)
            self.assertEqual(arm["session"]["jobs"]["offered"], 24)
            trace = arm["trace"]
            self.assertEqual(
                sum(trace[group]["offered"] for group in ("short", "long"))
                + trace["ineligible"],
                144,
            )
