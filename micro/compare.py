"""Paired loopback benchmark with mixed prompt lengths and generation budgets."""

import concurrent.futures as cf
import json
import statistics
import threading
import time
from pathlib import Path

import torch

from .batch import Scheduler
from .load import percentile, prompts, request
from .serve import Engine, parser, server


def summarize(runs):
    rows = [r for run in runs for r in run["requests"]]
    duration = sum(run["seconds"] for run in runs)
    first = [r["arrival_ms"][0] for r in rows]
    gaps = [y - x for r in rows for x, y in zip(r["arrival_ms"], r["arrival_ms"][1:])]
    return {
        "requests_s": len(rows) / duration,
        "tokens_s": sum(len(r["tokens"]) for r in rows) / duration,
        "ttft_p50_ms": statistics.median(first),
        "ttft_p95_ms": percentile(first, 0.95),
        "gap_p95_ms": percentile(gaps, 0.95),
        "total_p95_ms": percentile([r["total_ms"] for r in rows], 0.95),
        "queue_p50_ms": statistics.median(r["queue_ms"] for r in rows),
    }


def main():
    p = parser()
    p.add_argument("--out", type=Path, default=Path("local-batch.json"))
    p.add_argument("--sweep", action="store_true")
    p.add_argument("--long", action="store_true")
    a = p.parse_args()
    engine = Engine(a.weights, a.library, a.device, a.capacity, "none")
    scheduler = Scheduler(engine, 4)
    items = [(i, text + " More detail." * (i % 4)) for i, text in enumerate(prompts())]
    if a.long:
        items = [
            (i, text + (" Additional context for the order." * 85 if i % 2 else ""))
            for i, text in items
        ]
    budgets = [8, 4, 12, 6, 10, 5, 9, 7]
    modes = ["0", "64", "128", "256"] if a.sweep else ["serial", "continuous"]
    report = {
        "device": torch.cuda.get_device_name() if a.device == "cuda" else "cpu",
        "torch": torch.__version__,
        "clients": 4,
        "long": a.long,
        "capacity": a.capacity,
        "policy": "always",
        "budgets": budgets,
        "runs": {m: [] for m in modes},
    }
    with server(engine, 0) as http:
        thread = threading.Thread(target=http.serve_forever, daemon=True)
        thread.start()
        url = f"http://127.0.0.1:{http.server_port}/generate"

        def send(item):
            return request(url, item, budgets[item[0]])

        try:
            reference = [send(item)["tokens"] for item in items]
            report["reference"] = reference
            with cf.ThreadPoolExecutor(4) as pool:
                http.engine = scheduler
                list(pool.map(send, items))
                for trial in range(4):
                    order = (
                        modes[trial:] + modes[:trial]
                        if a.sweep
                        else modes[:: 1 if trial % 2 == 0 else -1]
                    )
                    for mode in order:
                        engine.reset("always")
                        scheduler.chunk = int(mode) if a.sweep else 0
                        scheduler.interruptions = 0
                        scheduler.histogram.clear()
                        http.engine = engine if mode == "serial" else scheduler
                        start = time.perf_counter()
                        rows = list(pool.map(send, items))
                        seconds = time.perf_counter() - start
                        if [r["tokens"] for r in rows] != reference:
                            raise RuntimeError("Token divergence")
                        histogram = dict(scheduler.histogram)
                        if mode == "continuous" and max(histogram, default=0) < 2:
                            raise RuntimeError("No shared decode step")
                        report["runs"][mode].append(
                            {
                                "seconds": seconds,
                                "requests": rows,
                                "batch_steps": histogram,
                                "interruptions": scheduler.interruptions,
                            }
                        )
                        print(trial, mode, round(seconds, 3), histogram, flush=True)
        finally:
            http.shutdown()
            thread.join()
            scheduler.close()
            engine.index.close()
    report["summary"] = {m: summarize(report["runs"][m]) for m in modes}
    a.out.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
