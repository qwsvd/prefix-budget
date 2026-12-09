"""Compare first-come-first-served with the native vLLM priority scheduler."""

import argparse
import hashlib
import json
from pathlib import Path

from .load_metrics import nearest_rank
from .mixed_serving import run_burst, summarize, tokenize, workload
from .session_serving import plan, replay, summarize_jobs
from .trace_serving import window

PRIORITIES = {
    "fcfs": None,
    "fcfs_cap": None,
    "equal": {"short": 0, "long": 0},
    "short_first": {"short": -1, "long": 0},
    "reserved": {"short": -1, "long": 0},
}
TRIALS = 3


def completion_p95(rows, kind):
    return nearest_rank(
        [
            row["from_arrival_elapsed_ms"]
            for row in rows
            if row["kind"] == kind and row["status"] == "completed"
        ],
        95,
    )


def request_summary(rows):
    result = summarize(rows)
    for kind, cohort in result.items():
        cohort["completion_p95_ms"] = completion_p95(rows, kind)
    return result


def workloads(base, model, ids, trace, trial, priorities):
    mixed = run_burst(base, model, workload(ids, trial, True, 16384), priorities)
    yield {"workload": "mixed", "requests": mixed, "summary": request_summary(mixed)}

    start = 1000 + trial * 48
    yield trace_run(base, model, ids, trace, start, priorities)

    short, jobs = plan(ids, 42 + trial)
    measured, outcomes = replay(base, model, short, jobs, priorities)
    yield {
        "workload": "session",
        "seed": 42 + trial,
        "requests": measured,
        "jobs": outcomes,
        "summary": {
            **request_summary(measured),
            "jobs": summarize_jobs(outcomes, 4000),
        },
    }


def trace_run(base, model, ids, trace, start, priorities):
    arrivals, excluded = window(trace, start, 48, 1.0, 16448, ids)
    measured = run_burst(base, model, arrivals, priorities) if arrivals else []
    return {
        "workload": "trace",
        "start": start,
        "ineligible": len(excluded),
        "requests": sorted(measured + excluded, key=lambda row: row["index"]),
        "summary": request_summary(measured),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--base", default="http://127.0.0.1:8765")
    parser.add_argument("--model", default="qwen38")
    parser.add_argument("--policy", choices=("fcfs", "priority"), required=True)
    parser.add_argument("--prefill-cap", type=int, default=0)
    parser.add_argument("--ordinary-prefill-limit", type=int)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--trace-only-start", type=int)
    parser.add_argument("--trials", type=int, default=TRIALS)
    args = parser.parse_args()
    if args.trials < 1 or (
        args.trace_only_start is not None and args.trace_only_start < 0
    ):
        parser.error("Expected positive trials and a nonnegative trace start")
    if args.prefill_cap < 0 or (args.prefill_cap and args.policy != "fcfs"):
        parser.error("A nonzero --prefill-cap describes an FCFS server")
    if args.ordinary_prefill_limit is not None and (
        args.ordinary_prefill_limit < 0 or args.policy != "priority"
    ):
        parser.error("--ordinary-prefill-limit describes a priority server")
    base = args.base.rstrip("/")
    ids = tokenize(base, args.model)
    if args.policy == "fcfs":
        arms = ["fcfs_cap" if args.prefill_cap else "fcfs"]
    elif args.ordinary_prefill_limit is not None:
        arms = ["reserved" if args.ordinary_prefill_limit else "short_first"]
    else:
        arms = ["equal", "short_first"]
    result = {
        "engine_policy": args.policy,
        "prefill_cap": args.prefill_cap,
        "ordinary_prefill_limit": args.ordinary_prefill_limit,
        "model": args.model,
        "corpus_ids": ids,
        "trace_sha256": hashlib.sha256(args.trace.read_bytes()).hexdigest(),
        "trials": args.trials,
        "runs": [],
    }
    warmup = run_burst(base, args.model, [("short", 0, 0, ids * 2, 8)])
    if warmup[0]["status"] != "completed":
        raise RuntimeError(f"Warmup failed: {warmup[0]}")
    for trial in range(args.trials):
        for arm in arms[:: 1 if trial % 2 == 0 else -1]:
            inputs = (base, args.model, ids, args.trace)
            if args.trace_only_start is None:
                runs = workloads(*inputs, trial, PRIORITIES[arm])
            else:
                start = args.trace_only_start + trial * 48
                runs = [trace_run(*inputs, start, PRIORITIES[arm])]
            for run in runs:
                run.update(trial=trial, arm=arm)
                result["runs"].append(run)
                temporary = args.out.with_suffix(".tmp")
                temporary.write_text(json.dumps(result, indent=2) + "\n")
                temporary.replace(args.out)
                print(trial, arm, run["workload"], run["summary"], flush=True)


if __name__ == "__main__":
    main()
