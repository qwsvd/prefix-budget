"""Closed-loop HTTP comparison with one shared GPU decoder."""

import concurrent.futures as cf
import json
import math
import statistics
import threading
import time
import urllib.request
from pathlib import Path

import torch

from .serve import BLOCK, Engine, parser, server


def prompts():
    for i, topic in enumerate(
        [
            "orders",
            "orders",
            "returns",
            "delivery",
            "orders",
            "billing",
            "orders",
            "orders",
        ]
    ):
        yield (
            "Department "
            + topic
            + ". "
            + "Read the customer request. Preserve all identifiers and answer in one short sentence. "
            * 12
            + f"Request {i}: Where is my parcel? Answer:"
        )


def request(url, item, count=6):
    i, prompt = item
    body = json.dumps({"prompt": prompt, "max_tokens": count}).encode()
    start = time.perf_counter()
    times = []
    tokens = []
    with urllib.request.urlopen(
        urllib.request.Request(url, body, {"Content-Type": "application/json"}),
        timeout=120,
    ) as response:
        for line in response:
            now = time.perf_counter()
            event = json.loads(line)
            if event.get("done"):
                break
            times.append((now - start) * 1000)
            tokens.append(event["token"])
            meta = event
        else:
            raise RuntimeError("Truncated response")
    if not tokens:
        raise RuntimeError("Missing output")
    return {
        "id": i,
        "tokens": tokens,
        "arrival_ms": times,
        "queue_ms": meta["queue_ms"],
        "reused": meta["reused"],
        "input_tokens": meta["input_tokens"],
        "total_ms": (time.perf_counter() - start) * 1000,
    }


def percentile(values, p):
    return sorted(values)[math.ceil(len(values) * p) - 1]


def main():
    p = parser()
    p.add_argument("--out", type=Path, default=Path("local-service.json"))
    a = p.parse_args()
    engine = Engine(a.weights, a.library, a.device, a.capacity, "none")
    modes = ["none", "always", "second"]
    report = {
        "device": torch.cuda.get_device_name() if a.device == "cuda" else "cpu",
        "torch": torch.__version__,
        "capacity": a.capacity,
        "block": BLOCK,
        "clients": 4,
        "runs": {m: [] for m in modes},
    }
    reference = None
    with server(engine, 0) as http:
        thread = threading.Thread(target=http.serve_forever, daemon=True)
        thread.start()
        url = f"http://127.0.0.1:{http.server_port}/generate"
        try:
            request(url, (0, next(prompts())))
            with cf.ThreadPoolExecutor(4) as pool:
                for trial in range(3):
                    for mode in modes[trial:] + modes[:trial]:
                        engine.reset(mode)
                        start = time.perf_counter()
                        rows = list(
                            pool.map(
                                lambda item: request(url, item), enumerate(prompts())
                            )
                        )
                        elapsed = time.perf_counter() - start
                        outputs = [r["tokens"] for r in rows]
                        if reference is None:
                            reference = outputs
                        if outputs != reference:
                            raise RuntimeError("Generated tokens differ")
                        report["runs"][mode].append(
                            {"seconds": elapsed, "requests": rows}
                        )
                        print(trial, mode, round(elapsed, 3), flush=True)
        finally:
            http.shutdown()
            thread.join()
    report["summary"] = {}
    for mode, runs in report["runs"].items():
        rows = [r for run in runs for r in run["requests"]]
        first = [r["arrival_ms"][0] for r in rows]
        gaps = [
            b - a for r in rows for a, b in zip(r["arrival_ms"], r["arrival_ms"][1:])
        ]
        report["summary"][mode] = {
            "requests_s": len(rows) / sum(r["seconds"] for r in runs),
            "ttft_p50_ms": statistics.median(first),
            "ttft_p95_ms": percentile(first, 0.95),
            "queue_p50_ms": statistics.median(r["queue_ms"] for r in rows),
            "gap_p95_ms": percentile(gaps, 0.95) if gaps else None,
            "reused": sum(r["reused"] for r in rows),
        }
    a.out.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
