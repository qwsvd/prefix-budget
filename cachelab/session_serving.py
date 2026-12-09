"""Measure whole-job latency for synthetic dependent tool turns."""

import argparse
import concurrent.futures as cf
import json
import random
import time
from dataclasses import dataclass
from pathlib import Path

from .load_metrics import nearest_rank, positive_ms
from .mixed_serving import send_arrival, summarize, tokenize


@dataclass(frozen=True)
class Job:
    index: int
    start: float
    prompts: tuple
    waits: tuple


def plan(ids, seed):
    """Keep prompts fixed across engines while enforcing temporal dependencies."""
    rng = random.Random(seed)
    short = [("short", i, 0.1 * i, rng.choices(ids, k=512), 32) for i in range(24)]
    jobs = []
    for i in range(8):
        prompt = rng.choices(ids, k=4096)
        prompts = [tuple(prompt)]
        for _ in range(2):
            prompt.extend(rng.choices(ids, k=1536))
            prompts.append(tuple(prompt))
        jobs.append(Job(i, 0.25 + 0.05 * i, tuple(prompts), (0.05, 0.15)))
    return short, jobs


def run_job(base, model, origin, job, priority=None):
    turns = []
    due = job.start
    for i, prompt in enumerate(job.prompts):
        if i:
            # The mock tool starts after the previous response is complete.
            due = time.perf_counter() - origin + job.waits[i - 1]
        result = send_arrival(
            base, model, origin, ("long", i, due, list(prompt), 64), priority
        )
        turns.append(result)
        if result["status"] != "completed":
            break
    finished = turns[-1]["due_ms"] + turns[-1]["from_arrival_elapsed_ms"]
    return {
        "index": job.index,
        "status": "completed"
        if len(turns) == len(job.prompts) and turns[-1]["status"] == "completed"
        else "failed",
        "arrival_ms": job.start * 1000,
        "elapsed_ms": finished - job.start * 1000,
        "turns_expected": len(job.prompts),
        "turns": turns,
    }


def summarize_jobs(jobs, deadline):
    completed = [job["elapsed_ms"] for job in jobs if job["status"] == "completed"]
    return {
        "offered": len(jobs),
        "completed": len(completed),
        "completion_p95_ms": nearest_rank(completed, 95),
        "deadline_ms": deadline,
        "met_deadline": sum(elapsed <= deadline for elapsed in completed),
    }


def replay(base, model, short, jobs, priorities=None):
    origin = time.perf_counter() + 0.2
    short_priority = priorities["short"] if priorities is not None else None
    long_priority = priorities["long"] if priorities is not None else None
    with cf.ThreadPoolExecutor(len(short) + len(jobs)) as pool:
        short_futures = [
            pool.submit(send_arrival, base, model, origin, request, short_priority)
            for request in short
        ]
        job_futures = [
            pool.submit(run_job, base, model, origin, job, long_priority)
            for job in jobs
        ]
        return [f.result() for f in short_futures], [f.result() for f in job_futures]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default="http://127.0.0.1:8765")
    parser.add_argument("--model", default="qwen38")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--short-deadline-ms", type=positive_ms, default=500)
    parser.add_argument("--job-deadline-ms", type=positive_ms, default=4000)
    parser.add_argument("--out", type=Path, default=Path("local-session-serving.json"))
    a = parser.parse_args()
    base = a.base.rstrip("/")
    ids = tokenize(base, a.model)
    short, planned_jobs = plan(ids, a.seed)
    warmup = send_arrival(base, a.model, time.perf_counter(), ("short", 0, 0, ids, 8))
    if warmup["status"] != "completed":
        raise RuntimeError(f"Warmup failed: {warmup}")
    requests, jobs = replay(base, a.model, short, planned_jobs)
    summary = {
        "short": summarize(requests, a.short_deadline_ms)["short"],
        "jobs": summarize_jobs(jobs, a.job_deadline_ms),
    }
    report = {
        "model": a.model,
        "seed": a.seed,
        "corpus_ids": ids,
        "summary": summary,
        "short_requests": requests,
        "jobs": jobs,
    }
    a.out.write_text(json.dumps(report, indent=2) + "\n")
    print(summary, flush=True)


if __name__ == "__main__":
    main()
