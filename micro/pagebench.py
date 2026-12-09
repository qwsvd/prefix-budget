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


def timed(fn, samples):
    def call(*args, **kwargs):
        start = time.perf_counter()
        result = fn(*args, **kwargs)
        samples.append((time.perf_counter() - start) * 1000)
        return result

    return call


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
    comparison.add_argument(
        "--grouped",
        action="store_true",
        help="Compare expanded and grouped prefill with tiled decode",
    )
    comparison.add_argument(
        "--packed", action="store_true", help="Compare separate and packed projections"
    )
    comparison.add_argument(
        "--graphs", action="store_true", help="Compare eager and CUDA Graph decode"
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
    if a.grouped:
        modes = ["expanded", "grouped"]
    if a.packed:
        engine.model.pack_projections()
        engine.model.packed = False
        modes = ["expanded", "packed"]
    graphs = {}
    if a.graphs:
        engine.model.pack_projections()
        engine.model.packed = False
        modes = ["eager", "graph"]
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
            for trial in range(
                -1 if a.parallel or a.tiled or a.grouped or a.packed or a.graphs else 0,
                4,
            ):
                for mode in modes[::-1] if trial % 2 else modes:
                    engine.model.packed = mode == "packed" or a.graphs
                    engine.model.grouped_prefill = mode == "grouped"
                    engine.reset("always")
                    gc.collect()
                    torch.cuda.reset_peak_memory_stats()
                    scheduler = Scheduler(engine, 4, paged=mode != "dense")
                    if scheduler.decoder.pages:
                        scheduler.decoder.pages.fused = mode != "separate"
                        scheduler.decoder.pages.parallel = mode == "parallel"
                        scheduler.decoder.pages.tiled = (
                            mode == "tiled" or a.grouped or a.packed or a.graphs
                        )
                    if mode == "graph":
                        scheduler.decoder.graphs = graphs
                    before = len(graphs)
                    phases = {"prefill": [], "decode": []}
                    original_prefill = engine.prefill
                    original_step = scheduler.decoder.step
                    engine.prefill = timed(original_prefill, phases["prefill"])
                    scheduler.decoder.step = timed(original_step, phases["decode"])
                    http.engine = scheduler
                    try:
                        start = time.perf_counter()
                        rows = list(pool.map(send, items))
                        seconds = time.perf_counter() - start
                    finally:
                        scheduler.close()
                        engine.prefill = original_prefill
                        scheduler.decoder.step = original_step
                        del original_step
                        http.engine = engine
                    if [r["tokens"] for r in rows] != reference:
                        raise RuntimeError("Token divergence")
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
                        "worker_ms": phases,
                        "requests": rows,
                        "decode_bytes": payload,
                        "peak_bytes": torch.cuda.max_memory_allocated(),
                        "reuses": pages.reuses if pages else 0,
                    }
                    if a.graphs:
                        result["replays"] = dict(scheduler.decoder.replays)
                        result["captures"] = len(graphs) - before
                    if trial < 0:
                        if a.graphs:
                            report.setdefault("cold", {})[mode] = result
                    else:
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
