"""Materialize anonymized Mooncake block paths for HTTP trace replay."""

import argparse
import hashlib
import json
import math
from pathlib import Path

from .data import read
from .load_metrics import positive_ms
from .mixed_serving import run_burst, summarize, tokenize

TRACE_BLOCK = 512


def synthetic_tokens(row, row_id, vocabulary):
    tokens = []
    for block in row.path:
        digest = hashlib.shake_256(f"prefix:{block}".encode()).digest(TRACE_BLOCK * 4)
        tokens.extend(
            vocabulary[int.from_bytes(digest[i : i + 4], "little") % len(vocabulary)]
            for i in range(0, len(digest), 4)
        )
    tail = row.tokens - len(tokens)
    digest = hashlib.shake_256(f"tail:{row_id}".encode()).digest(tail * 4)
    tokens.extend(
        vocabulary[int.from_bytes(digest[i : i + 4], "little") % len(vocabulary)]
        for i in range(0, len(digest), 4)
    )
    return tokens


def window(path, start, count, speed, context, vocabulary):
    if (
        start < 0
        or not 1 <= count <= 128
        or not math.isfinite(speed)
        or speed <= 0
        or context <= 0
        or len(set(vocabulary)) < 16
    ):
        raise ValueError("Invalid window, speed, context or token vocabulary")
    rows = read(path)[start : start + count]
    if len(rows) != count:
        raise ValueError("Window extends past the end of the trace")
    selected = []
    with path.open(encoding="utf-8-sig") as src:
        for i, line in enumerate(src):
            if start <= i < start + count:
                selected.append(json.loads(line)["output_length"])
            if i == start + count - 1:
                break
    accepted = []
    excluded = []
    for index, (row, limit) in enumerate(zip(rows, selected, strict=True), start=start):
        if type(limit) is not int or limit < 0:
            raise ValueError(f"Invalid output length at row {index}")
        due = (row.time - rows[0].time) / (1000 * speed)
        kind = "short" if row.tokens <= 2048 else "long"
        if not row.tokens or not limit or row.tokens + limit > context:
            excluded.append(
                {
                    "kind": kind,
                    "index": index,
                    "due_ms": due * 1000,
                    "input_tokens": row.tokens,
                    "output_limit": limit,
                    "status": "ineligible",
                }
            )
            continue
        accepted.append(
            (kind, index, due, synthetic_tokens(row, index, vocabulary), limit)
        )
    return accepted, excluded


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--count", type=int, default=48)
    parser.add_argument("--speed", type=float, default=1.0)
    parser.add_argument("--context", type=int, default=16448)
    parser.add_argument("--deadline-ms", type=positive_ms, default=500)
    parser.add_argument("--base", default="http://127.0.0.1:8765")
    parser.add_argument("--model", default="qwen38")
    parser.add_argument("--out", type=Path, default=Path("local-trace-serving.json"))
    args = parser.parse_args()
    base = args.base.rstrip("/")
    ids = tokenize(base, args.model)
    arrivals, excluded = window(
        args.trace, args.start, args.count, args.speed, args.context, ids
    )
    measured = run_burst(base, args.model, arrivals) if arrivals else []
    report = {
        "trace_sha256": hashlib.sha256(args.trace.read_bytes()).hexdigest(),
        "model": args.model,
        "start": args.start,
        "count": args.count,
        "speed": args.speed,
        "context": args.context,
        "corpus_ids": ids,
        "ineligible": len(excluded),
        "summary": summarize(measured, args.deadline_ms),
        "requests": sorted(measured + excluded, key=lambda r: r["index"]),
    }
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(report["summary"], f"ineligible={report['ineligible']}", flush=True)


if __name__ == "__main__":
    main()
