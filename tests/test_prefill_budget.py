import unittest
from types import SimpleNamespace

from cachelab.prefill_budget import StepPrefillBudget


def request(request_id, priority=0, prompt=4096, computed=0):
    return SimpleNamespace(
        request_id=request_id,
        priority=priority,
        num_prompt_tokens=prompt,
        num_computed_tokens=computed,
    )


class StepPrefillBudgetTests(unittest.TestCase):
    def test_shared_cap_and_refund(self):
        urgent = request("urgent", priority=-1)
        a, b = request("a"), request("b")
        step = StepPrefillBudget(1664, [a, b], [urgent], [])
        self.assertTrue(step.active)
        self.assertEqual(step.cap(a, 2000), 1664)
        step.charge(a, 1000)
        self.assertEqual(step.cap(b, 6000), 664)
        step.charge(b, 664)
        self.assertEqual(step.cap(b, 250), 0)
        with self.assertRaisesRegex(RuntimeError, "exceeded"):
            step.charge(b, 1)
        self.assertEqual(step.cap(urgent, 512), 512)
        step.charge(urgent, 512)
        self.assertEqual(step.remaining, 0)
        step.refund("a")
        step.refund("a")
        self.assertEqual(step.remaining, 1000)

    def test_decode_and_uncapped_steps_preserve_upstream_budget(self):
        normal = request("normal")
        decode = request("decode", computed=4096)
        urgent = request("urgent", priority=-1)
        for step in (
            StepPrefillBudget(1664, [normal], [], []),
            StepPrefillBudget(0, [normal, urgent], [], []),
        ):
            self.assertFalse(step.active)
            self.assertEqual(step.cap(normal, 8192), 8192)
            step.charge(normal, 8192)
            self.assertFalse(step.spent)
        step = StepPrefillBudget(832, [], [], [urgent])
        self.assertEqual(step.cap(decode, 512), 512)
        step.charge(decode, 1)
        self.assertEqual(step.remaining, 832)

    def test_waiting_can_use_the_computed_offset(self):
        req = request("part", prompt=4096)
        urgent = request("urgent", priority=-1)
        step = StepPrefillBudget(832, [], [urgent], [])
        self.assertEqual(step.cap(req, 2000, computed=4090), 832)
        step.charge(req, 20, computed=4090)
        self.assertEqual(step.remaining, 826)


class ArchivedBudgetStudy(unittest.TestCase):
    def test_replays_match_and_caps_are_observed(self):
        import json
        from pathlib import Path

        from cachelab.priority_report import summarize_study

        def read(name):
            return json.loads(Path("docs", name).read_text())

        fcfs = read("qwen38-priority-fcfs.json")
        control = read("qwen38-budget-0.json")
        reserved = read("qwen38-budget-1664.json")
        self.assertEqual(
            [control["ordinary_prefill_limit"], reserved["ordinary_prefill_limit"]],
            [0, 1664],
        )
        self.assertEqual([len(control["runs"]), len(reserved["runs"])], [9, 9])
        self.assertEqual(control["trace_sha256"], reserved["trace_sha256"])
        summary = summarize_study([fcfs, control, reserved])
        self.assertEqual(summary["short_first"]["mixed"]["short"]["offered"], 72)
        self.assertEqual(summary["reserved"]["mixed"]["short"]["offered"], 72)

        counters = read("qwen38-budget-counters.json")
        self.assertTrue(counters)
        self.assertEqual(max(row["max_ordinary_prefill"] for row in counters), 1664)
        self.assertTrue(
            all(row["max_ordinary_prefill"] <= row["limit"] for row in counters)
        )
        self.assertEqual(
            summarize_study([control, reserved])["reserved"], summary["reserved"]
        )
        for report in (control, reserved):
            report["runs"] = [
                run for run in report["runs"] if run["workload"] == "trace"
            ]
        summarize_study([control, reserved])
        reserved["runs"][0]["start"] += 48
        with self.assertRaisesRegex(ValueError, "Trace window"):
            summarize_study([control, reserved])
        reserved["runs"][0]["start"] -= 48
        for report in (control, reserved):
            report["runs"].pop()
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            summarize_study([control, reserved])
