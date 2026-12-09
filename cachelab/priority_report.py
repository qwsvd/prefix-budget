"""Validate and summarize priority-policy trials by workload and cohort."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

from .priority_serving import PRIORITIES, request_summary
from .session_serving import summarize_jobs


def arrival_signature(rows):
    return [
        (
            r["kind"],
            r["index"],
            r["due_ms"],
            r["input_tokens"],
            r.get("prompt_sha256"),
            r.get("output_limit"),
        )
        for r in rows
    ]


def summarize_study(reports):
    arms = defaultdict(dict)
    for report in reports:
        for field in ("model", "trace_sha256", "corpus_ids", "trials"):
            if report.get(field) != reports[0].get(field):
                raise ValueError(f"Mismatched {field}")
        for run in report["runs"]:
            label = run["arm"]
            key = run["workload"], run["trial"]
            if key in arms[label]:
                raise ValueError(f"Repeated trial {label} {key}")
            arms[label][key] = run
    if "fcfs" in arms:
        control = arms["fcfs"]
    elif set(arms) == {"short_first", "reserved"}:
        control = arms["short_first"]
    else:
        raise ValueError("Expected FCFS or matched priority arms")
    result = {}
    for label, runs in arms.items():
        if runs.keys() != control.keys():
            raise ValueError(f"Missing or extra trial in {label}")
        policy = PRIORITIES[label]
        if "trials" in reports[0]:
            expected_trials = set(range(reports[0]["trials"]))
            for workload in {key[0] for key in runs}:
                if {i for kind, i in runs if kind == workload} != expected_trials:
                    raise ValueError(f"Incomplete {workload} trials in {label}")
        workloads = defaultdict(list)
        for key, run in sorted(runs.items()):
            reference = control[key]
            if run.get("start") != reference.get("start"):
                raise ValueError(f"Trace window differs in {label} {key}")
            if arrival_signature(run["requests"]) != arrival_signature(
                reference["requests"]
            ):
                raise ValueError(f"Request arrivals differ in {label} {key}")
            for row in run["requests"]:
                expected = (
                    policy[row["kind"]]
                    if policy and row["status"] != "ineligible"
                    else None
                )
                if row.get("priority") != expected:
                    raise ValueError(f"Unexpected request priority in {label} {key}")
            if key[0] == "session":
                for job, before in zip(run["jobs"], reference["jobs"], strict=True):
                    identity = (job["index"], job["arrival_ms"], job["turns_expected"])
                    if identity != (
                        before["index"],
                        before["arrival_ms"],
                        before["turns_expected"],
                    ):
                        raise ValueError(f"Job arrivals differ in {label} {key}")
                    for curr, prior in zip(job["turns"], before["turns"]):
                        if curr["prompt_sha256"] != prior["prompt_sha256"]:
                            raise ValueError(f"Job prompt differs in {label} {key}")
                    if any(
                        turn.get("priority") != (policy["long"] if policy else None)
                        for turn in job["turns"]
                    ):
                        raise ValueError(f"Unexpected job priority in {label} {key}")
            workloads[key[0]].append(run)
        cells = {}
        for kind, trials in workloads.items():
            rows = [
                r
                for run in trials
                for r in run["requests"]
                if r["status"] != "ineligible"
            ]
            summary = request_summary(rows)
            if kind == "trace":
                summary["ineligible"] = sum(t["ineligible"] for t in trials)
            if kind == "session":
                summary["jobs"] = summarize_jobs(
                    [j for t in trials for j in t["jobs"]], 4000
                )
            cells[kind] = summary
        result[label] = cells
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", type=Path, nargs="+")
    args = parser.parse_args()
    result = summarize_study([json.loads(p.read_text()) for p in args.reports])
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
