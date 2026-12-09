"""Alternate dense and paged HTTP runs on the same model and prompts."""

import concurrent.futures as cf
import gc
import json
import threading
import time
from pathlib import Path

import torch

from .batch import Scheduler
from .compare import summarize
from .load import prompts, request
from .serve import Engine, parser, server


def main():
    p = parser()
    comparison = p.add_mutually_exclusive_group()
    comparison.add_argument(
        "--parallel", action="store_true", help="Compare fused and parallel attention"
    )
    comparison.add_argument(
        "--fusion",
        action="store_true",
        help="Compare separate KV copies with fused append",
    )
    comparison.add_argument(
        "--tiled", action="store_true", help="Compare parallel and tiled attention"
    )
    p.add_argument("--long", action="store_true", help="Extend every second prompt")
    p.add_argument("--out", type=Path, default=Path("local-pages.json"))
    a = p.parse_args()
    if a.device != "cuda":
        p.error("CUDA required")
    engine = Engine(a.weights, a.library, a.device, a.capacity, "none")
    modes = ["separate", "fused"] if a.fusion else ["dense", "paged"]
    if a.parallel:
        modes = ["fused", "parallel"]
    if a.tiled:
        modes = ["parallel", "tiled"]
    report = {
        "device": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "capacity": a.capacity,
        "long": a.long,
        "runs": {mode: [] for mode in modes},
    }
    budgets = [8, 4, 12, 6, 10, 5, 9, 7]
    items = [(i, text + " More detail." * (i % 4)) for i, text in enumerate(prompts())]
    if a.long:
        items = [
            (i, text + (" Additional context for the order." * 85 if i % 2 else ""))
            for i, text in items
        ]
    with server(engine, 0) as http, cf.ThreadPoolExecutor(4) as pool:
        thread = threading.Thread(target=http.serve_forever, daemon=True)
        thread.start()
        url = f"http://127.0.0.1:{http.server_port}/generate"

        def send(item):
            return request(url, item, budgets[item[0]])

        try:
            reference = [send(item)["tokens"] for item in items]
            report["reference"] = reference
            for trial in range(-1 if a.parallel or a.tiled else 0, 4):
                for mode in modes[::-1] if trial % 2 else modes:
                    engine.reset("always")
                    gc.collect()
                    torch.cuda.reset_peak_memory_stats()
                    scheduler = Scheduler(engine, 4, paged=mode != "dense")
                    if scheduler.decoder.pages:
                        scheduler.decoder.pages.fused = mode != "separate"
                        scheduler.decoder.pages.parallel = mode == "parallel"
                        scheduler.decoder.pages.tiled = mode == "tiled"
                    http.engine = scheduler
                    try:
                        start = time.perf_counter()
                        rows = list(pool.map(send, items))
                        seconds = time.perf_counter() - start
                    finally:
                        scheduler.close()
                        http.engine = engine
                    if [r["tokens"] for r in rows] != reference:
                        raise RuntimeError("Token divergence")
                    if trial < 0:
                        del scheduler
                        continue
                    pages = scheduler.decoder.pages
                    if pages:
                        if pages.live or len(pages.free) != pages.allocated:
                            raise RuntimeError("Page leak")
                        payload = sum(t.numel() * t.element_size() for t in pages.free)
                    else:
                        storage = scheduler.decoder.storage
                        payload = storage.numel() * storage.element_size()
                        del storage
                    result = {
                        "seconds": seconds,
                        "requests": rows,
                        "decode_bytes": payload,
                        "peak_bytes": torch.cuda.max_memory_allocated(),
                        "reuses": pages.reuses if pages else 0,
                    }
                    report["runs"][mode].append(result)
                    print(
                        trial,
                        mode,
                        round(seconds, 3),
                        payload,
                        result["peak_bytes"],
                        flush=True,
                    )
                    del pages, scheduler
        finally:
            http.shutdown()
            thread.join()
            engine.index.close()
    report["summary"] = {m: summarize(runs) for m, runs in report["runs"].items()}
    a.out.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
