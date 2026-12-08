"""Replay the published token IDs against an OpenAI-compatible completions endpoint."""

import argparse
import concurrent.futures as cf
import json
import os
import statistics
import time
import urllib.request
from pathlib import Path


def parse_stream(lines, start):
    parts = []
    first = None
    usage = None
    finish = None
    for line in lines:
        line = line.decode("utf8").strip()
        if not line.startswith("data:"):
            continue
        payload = line[5:].strip()
        if payload == "[DONE]":
            break
        event = json.loads(payload)
        if event.get("error"):
            raise ValueError(str(event["error"]))
        usage = event.get("usage") or usage
        for choice in event.get("choices", []):
            text = choice.get("text") or ""
            if text and first is None:
                first = (time.perf_counter() - start) * 1000
            parts.append(text)
            finish = choice.get("finish_reason") or finish
    else:
        raise ValueError("Incomplete SSE response")
    if finish is None:
        raise ValueError("Missing finish reason")
    return {
        "text": "".join(parts),
        "first_text_ms": first,
        "finish": finish,
        "usage": usage,
    }


def measure(url, model, case):
    body = {
        "model": model,
        "prompt": case["input_ids"],
        "max_tokens": case["max_tokens"],
        "temperature": 0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    headers = {"Content-Type": "application/json"}
    if os.getenv("PREFIX_API_KEY"):
        headers["Authorization"] = "Bearer " + os.environ["PREFIX_API_KEY"]
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers=headers)
    start = time.perf_counter()
    with urllib.request.urlopen(req, timeout=120) as response:
        row = parse_stream(response, start)
    usage = row["usage"] or {}
    row.update(
        id=case["id"],
        total_ms=(time.perf_counter() - start) * 1000,
        text_match=row["text"] == case["text"],
        input_count_match=usage.get("prompt_tokens") == len(case["input_ids"]),
        output_count_match=usage.get("completion_tokens") == len(case["output_ids"]),
    )
    return row


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--url", required=True, help="Full /v1/completions URL")
    p.add_argument("--model", required=True)
    p.add_argument("--engine", required=True, help="Engine and version")
    p.add_argument("--hardware", required=True)
    p.add_argument(
        "--settings",
        required=True,
        help="Precision, cache policy, launch flags and revision",
    )
    p.add_argument("--out", type=Path, default=Path("local-external.json"))
    a = p.parse_args()
    reference = json.loads(Path("docs/reference.json").read_text(encoding="utf8"))
    cases = reference["cases"]

    def send(case):
        return measure(a.url, a.model, case)

    runs = []
    with cf.ThreadPoolExecutor(reference["clients"]) as pool:
        list(pool.map(send, cases))
        for _ in range(4):
            start = time.perf_counter()
            rows = list(pool.map(send, cases))
            runs.append({"seconds": time.perf_counter() - start, "requests": rows})
    rows = [r for run in runs for r in run["requests"]]
    matched = sum(
        all(r[k] for k in ("text_match", "input_count_match", "output_count_match"))
        for r in rows
    )
    first = [r["first_text_ms"] for r in rows if r["first_text_ms"] is not None]
    summary = {
        "matched": matched,
        "total": len(rows),
        "median_first_text_ms": statistics.median(first) if first else None,
    }
    if matched == len(rows):
        summary["tokens_s"] = sum(r["usage"]["completion_tokens"] for r in rows) / sum(
            run["seconds"] for run in runs
        )
    report = {
        "engine": a.engine,
        "model": a.model,
        "hardware": a.hardware,
        "settings": a.settings,
        "expected_revision": reference["revision"],
        "runs": runs,
        "summary": summary,
    }
    a.out.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf8"
    )
    print(summary)
    if matched != len(rows):
        raise SystemExit("Text or usage mismatch. Inspect the saved report.")


if __name__ == "__main__":
    main()
