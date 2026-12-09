"""Fixed arrivals keep offered load independent of response speed."""

import concurrent.futures as cf
import json
import threading
import time
import urllib.error
from pathlib import Path

import torch

from .batch import Scheduler
from .load import percentile, prompts, request
from .serve import Engine, parser, server


def replay(url, items, interval_ms=45):
    origin = time.perf_counter() + 0.1

    def send(i):
        due = origin + i * interval_ms / 1000
        time.sleep(max(0, due - time.perf_counter()))
        start = time.perf_counter()
        try:
            row = request(url, items[i % len(items)], 8)
            row["status"] = 200
        except urllib.error.HTTPError as exc:
            with exc:
                if (
                    exc.code != 503
                    or exc.headers.get("Retry-After") != "1"
                    or json.load(exc) != {"error": "queue_timeout"}
                ):
                    raise
            row = {"status": 503, "total_ms": 1000 * (time.perf_counter() - start)}
        row["launch_lag_ms"] = (start - due) * 1000
        return row

    with cf.ThreadPoolExecutor(24) as pool:
        return list(pool.map(send, range(24)))


def summarize(trials):
    rows = [row for trial in trials for row in trial]
    ok = [r for r in rows if r["status"] == 200]
    rejected = [r["total_ms"] for r in rows if r["status"] == 503]
    first = [r["arrival_ms"][0] for r in ok]
    return {
        "offered": len(rows),
        "completed": len(ok),
        "rejected": len(rejected),
        "first_within_400_ms": sum(t <= 400 for t in first),
        "first_p95_ms": percentile(first, 0.95) if first else None,
        "rejection_p95_ms": percentile(rejected, 0.95) if rejected else None,
        "launch_lag_max_ms": max(r["launch_lag_ms"] for r in rows),
    }


def main():
    p = parser()
    p.add_argument("--out", type=Path, default=Path("local-overload.json"))
    p.add_argument("--interval-ms", type=int, default=45)
    a = p.parse_args()
    if a.interval_ms <= 0:
        p.error("interval must be positive")
    if a.device != "cuda":
        p.error("CUDA required")
    engine = Engine(a.weights, a.library, a.device, a.capacity, "none")
    items = list(enumerate(prompts()))
    runs = {0: [], 200: []}
    with server(engine, 0) as http:
        thread = threading.Thread(target=http.serve_forever, daemon=True)
        thread.start()
        url = f"http://127.0.0.1:{http.server_port}/generate"
        try:
            reference = [request(url, item, 8)["tokens"] for item in items]
            for trial in range(-1, 4):
                for budget in list(runs)[:: 1 if trial % 2 == 0 else -1]:
                    engine.reset("always")
                    scheduler = Scheduler(engine, 4, paged=True, queue_ms=budget)
                    http.engine = scheduler
                    try:
                        rows = replay(url, items, a.interval_ms)
                    finally:
                        scheduler.close()
                        http.engine = engine
                    if any(
                        r["tokens"] != reference[r["id"]]
                        for r in rows
                        if r["status"] == 200
                    ):
                        raise RuntimeError("Token divergence")
                    if trial >= 0:
                        runs[budget].append(rows)
                    print(trial, budget, summarize([rows]), flush=True)
        finally:
            http.shutdown()
            thread.join()
            engine.index.close()
    report = {
        "device": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "capacity": a.capacity,
        "interval_ms": a.interval_ms,
        "reference": reference,
        "runs": runs,
        "summary": {k: summarize(v) for k, v in runs.items()},
    }
    a.out.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
