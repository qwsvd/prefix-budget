import json
import unittest
from pathlib import Path

from cachelab.data import HASH
from cachelab.mixed_serving import summarize
from cachelab.session_serving import summarize_jobs


def read(name):
    return json.loads(Path("docs", name + "-qwen38.json").read_text())


class BaselineArchive(unittest.TestCase):
    def test_mixed_uses_the_same_short_arrivals(self):
        paired = {}
        for run in read("mixed")["runs"]:
            rows = run["requests"]
            self.assertEqual(summarize(rows), run["summary"])
            self.assertEqual(len(rows), 32 if run["mixed"] else 24)
            pairs = paired.setdefault(run["trial"], {})
            self.assertNotIn(run["mixed"], pairs)
            pairs[run["mixed"]] = [
                (r["index"], r["due_ms"], r["prompt_sha256"])
                for r in rows
                if r["kind"] == "short"
            ]
        self.assertEqual(len(paired), 3)
        for pair in paired.values():
            self.assertEqual(len(pair[False]), 24)
            self.assertEqual(pair[False], pair[True])

    def test_trace_accounts_for_each_original_arrival(self):
        data = read("toolagent")
        self.assertEqual(data["trace_sha256"], HASH["toolagent"])
        self.assertEqual(data["count"], len(data["requests"]))
        rows = [r for r in data["requests"] if r["status"] != "ineligible"]
        self.assertEqual(data["ineligible"], data["count"] - len(rows))
        self.assertEqual(data["summary"], summarize(rows))

    def test_session_summary_uses_job_outcomes(self):
        data = read("sessions")
        self.assertEqual(len(data["jobs"]), 8)
        self.assertEqual(data["summary"]["jobs"], summarize_jobs(data["jobs"], 4000))
        self.assertEqual(
            data["summary"]["short"], summarize(data["short_requests"])["short"]
        )
        for job in data["jobs"]:
            for previous, next_turn in zip(job["turns"], job["turns"][1:]):
                self.assertGreaterEqual(
                    next_turn["due_ms"],
                    previous["due_ms"] + previous["from_arrival_elapsed_ms"],
                )

    def test_batch_ablation_reuses_each_planned_arrival(self):
        base = read("mixed")["runs"]
        other = json.loads(Path("docs/mixed-qwen38-1024.json").read_text())["runs"]
        self.assertEqual(len(base), len(other))
        for a, b in zip(base, other, strict=True):
            self.assertEqual((a["trial"], a["mixed"]), (b["trial"], b["mixed"]))
            self.assertEqual(b["summary"], summarize(b["requests"]))
            keys = ("index", "kind", "due_ms", "input_tokens", "prompt_sha256")
            self.assertEqual(
                [tuple(row[k] for k in keys) for row in a["requests"]],
                [tuple(row[k] for k in keys) for row in b["requests"]],
            )

    def test_explicit_generation_archived(self):
        data = json.loads(Path("docs/first-generation-qwen38.json").read_text())
        self.assertEqual(
            data["response"]["choices"][0]["message"]["content"].strip(), "42"
        )
        self.assertGreater(data["response"]["usage"]["completion_tokens"], 0)
