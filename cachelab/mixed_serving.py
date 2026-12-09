"""Measure how long prefills affect short requests on a vLLM server."""

import argparse
import concurrent.futures as cf
import hashlib
import json
import random
import statistics
import time
import urllib.error
import urllib.request
from pathlib import Path

from .external import parse_stream
from .load_metrics import nearest_rank, positive_ms

SHORT_COUNT = 24
SHORT_INTERVAL = 0.10
LONG_COUNT = 8


def post(base, path, body):
    req = urllib.request.Request(
        base + path,
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    return urllib.request.urlopen(req, timeout=240)


def tokenize(base, model):
    # The tokenizer supplies ordinary text IDs without a chat template or BOS.
    with post(
        base,
        "/tokenize",
        {
            "model": model,
            "prompt": (
                "The warehouse received replacement parts for the delivery fleet. "
                "The customer asked the service team to locate a missing shipment. "
                "Use the inventory records to explain what happened. "
                "The record has an order number, date, location and tracking code. "
            ),
            "add_special_tokens": False,
        },
    ) as response:
        return json.load(response)["tokens"]


def workload(ids, seed, mixed, long_tokens):
    # Keep short prompts and their offered times identical across modes.
    rng = random.Random(seed)
    arrivals = [
        ("short", i, i * SHORT_INTERVAL, rng.choices(ids, k=512), 32)
        for i in range(SHORT_COUNT)
    ]
    if mixed:
        arrivals += [
            ("long", i, 0.25 + i * 0.025, rng.choices(ids, k=long_tokens), 64)
            for i in range(LONG_COUNT)
        ]
    return arrivals


def send_arrival(base, model, origin, arrival, priority=None):
    kind, index, offset, tokens, limit = arrival
    due = origin + offset
    time.sleep(max(0, due - time.perf_counter()))
    dispatched = time.perf_counter()
    row = {
        "kind": kind,
        "index": index,
        "input_tokens": len(tokens),
        "due_ms": offset * 1000,
        "dispatch_lag_ms": max(0, (dispatched - due) * 1000),
        "prompt_sha256": hashlib.sha256(json.dumps(tokens).encode()).hexdigest(),
    }
    body = {
        "model": model,
        "prompt": tokens,
        "max_tokens": limit,
        "ignore_eos": True,
        "temperature": 0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if priority is not None:
        body["priority"] = priority
        row["priority"] = priority
    try:
        with post(base, "/v1/completions", body) as response:
            result = parse_stream(response, dispatched)
        usage = result["usage"] or {}
        first = result["first_text_ms"]
        if (
            first is None
            or usage.get("prompt_tokens") != len(tokens)
            or usage.get("completion_tokens") != limit
        ):
            raise ValueError(f"Unexpected stream counts: {usage}")
        row.update(
            status="completed",
            first_visible_ms=first,
            from_arrival_first_visible_ms=first + row["dispatch_lag_ms"],
            output_tokens=limit,
            answer_sha256=hashlib.sha256(result["text"].encode("utf8")).hexdigest(),
        )
    except urllib.error.HTTPError as exc:
        with exc:
            row.update(status="failed", error=str(exc), http_status=exc.code)
    except (urllib.error.URLError, TimeoutError, ValueError) as exc:
        row.update(status="failed", error=str(exc))
    row["elapsed_ms"] = (time.perf_counter() - dispatched) * 1000
    row["from_arrival_elapsed_ms"] = row["elapsed_ms"] + row["dispatch_lag_ms"]
    return row


def run_burst(base, model, arrivals, priorities=None):
    origin = time.perf_counter() + 0.15

    def send(arrival):
        priority = priorities[arrival[0]] if priorities is not None else None
        return send_arrival(base, model, origin, arrival, priority)

    with cf.ThreadPoolExecutor(len(arrivals)) as pool:
        return list(pool.map(send, arrivals))


def summarize(rows, deadline_ms=500):
    result = {}
    for kind in ("short", "long"):
        offered = [row for row in rows if row["kind"] == kind]
        if not offered:
            continue
        completed = [r for r in offered if r["status"] == "completed"]
        first = [r["first_visible_ms"] for r in completed]
        from_arrival = [r["from_arrival_first_visible_ms"] for r in completed]
        result[kind] = {
            "offered": len(offered),
            "completed": len(completed),
            "first_visible_p50_ms": statistics.median(first) if first else None,
            "first_visible_p95_ms": nearest_rank(first, 95),
            "from_arrival_first_visible_p95_ms": nearest_rank(from_arrival, 95),
            "deadline_ms": deadline_ms,
            "met_deadline": sum(t <= deadline_ms for t in from_arrival),
            "max_dispatch_lag_ms": max(r["dispatch_lag_ms"] for r in offered),
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default="http://127.0.0.1:8765")
    parser.add_argument("--model", default="qwen38")
    parser.add_argument("--long-tokens", type=int, default=16384)
    parser.add_argument("--pairs", type=int, default=3)
    parser.add_argument("--deadline-ms", type=positive_ms, default=500)
    parser.add_argument("--out", type=Path, default=Path("local-mixed-serving.json"))
    args = parser.parse_args()
    if args.long_tokens <= 512 or args.pairs <= 0:
        parser.error("Expected more than 512 long tokens and at least one pair")
    base = args.base.rstrip("/")
    ids = tokenize(base, args.model)
    report = {
        "model": args.model,
        "corpus_ids": ids,
        "long_tokens": args.long_tokens,
        "runs": [],
    }
    warmup = run_burst(base, args.model, [("short", 0, 0, ids * 2, 8)])
    if warmup[0]["status"] != "completed":
        raise RuntimeError(f"Warmup failed: {warmup[0]}")
    for trial in range(args.pairs):
        for mixed in (False, True)[:: 1 if trial % 2 == 0 else -1]:
            rows = run_burst(
                base, args.model, workload(ids, trial, mixed, args.long_tokens)
            )
            summary = summarize(rows, args.deadline_ms)
            report["runs"].append(
                {"trial": trial, "mixed": mixed, "summary": summary, "requests": rows}
            )
            args.out.write_text(json.dumps(report, indent=2) + "\n")
            print(trial, mixed, summary, flush=True)


if __name__ == "__main__":
    main()
