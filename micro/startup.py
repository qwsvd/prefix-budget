"""Measure startup and first traffic in fresh processes per mode and trial."""

import concurrent.futures as cf
import json
import subprocess
import sys
import threading
import time
from pathlib import Path

import torch

from .batch import Scheduler
from .load import prompts, request
from .serve import Engine, parser, server


def memory():
    torch.cuda.synchronize()
    return {
        "allocated": torch.cuda.memory_allocated(),
        "reserved": torch.cuda.memory_reserved(),
        "peak": torch.cuda.max_memory_allocated(),
    }


def run(a):
    engine = Engine(a.weights, a.library, "cuda", a.capacity, "always")
    engine.model.pack_projections()
    scheduler = Scheduler(engine, 4, paged=True)
    decoder = scheduler.decoder
    decoder.pages.tiled = True
    if a.mode != "eager":
        decoder.graphs = {}
    items = list(enumerate(prompts()))
    report = {
        "mode": a.mode,
        "device": torch.cuda.get_device_name(),
        "torch": torch.__version__,
    }
    try:
        with server(scheduler, 0) as http, cf.ThreadPoolExecutor(4) as pool:
            url = f"http://127.0.0.1:{http.server_port}/generate"
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            report["before"] = memory()
            start = time.perf_counter()
            if a.mode == "prewarm":
                decoder.prewarm(4)
            torch.cuda.synchronize()
            report["setup_ms"] = (time.perf_counter() - start) * 1000
            report["ready"] = memory()
            report["ready_graphs"] = len(decoder.graphs or {})
            thread = threading.Thread(target=http.serve_forever, daemon=True)
            thread.start()
            try:
                report["bursts"] = []
                for _ in range(2):
                    engine.reset("always")
                    start = time.perf_counter()
                    rows = list(pool.map(lambda item: request(url, item, 8), items))
                    elapsed = (time.perf_counter() - start) * 1000
                    report["bursts"].append(
                        {
                            "ms": elapsed,
                            "requests": rows,
                            "memory": memory(),
                            "graphs": len(decoder.graphs or {}),
                            "pages": decoder.pages.allocated,
                        }
                    )
            finally:
                http.shutdown()
                thread.join()
    finally:
        scheduler.close()
        engine.index.close()
    return report


def main():
    p = parser()
    modes = ["eager", "lazy", "prewarm"]
    p.add_argument("--mode", choices=modes)
    p.add_argument("--out", type=Path, default=Path("local-startup.json"))
    a = p.parse_args()
    if a.device != "cuda":
        p.error("CUDA required")
    if a.mode:
        print(json.dumps(run(a)))
        return
    runs = []
    reference = None
    for trial in range(3):
        for mode in modes[trial:] + modes[:trial]:
            cmd = [
                sys.executable,
                "-m",
                "micro.startup",
                "--mode",
                mode,
                "--library",
                a.library,
                "--weights",
                str(a.weights),
                "--capacity",
                str(a.capacity),
            ]
            row = json.loads(subprocess.check_output(cmd))
            for burst in row["bursts"]:
                tokens = [r["tokens"] for r in burst["requests"]]
                if reference is None:
                    reference = tokens
                if tokens != reference:
                    raise RuntimeError("Divergent output")
            runs.append(row)
            print(
                trial,
                mode,
                row["setup_ms"],
                [b["ms"] for b in row["bursts"]],
                flush=True,
            )
    a.out.write_text(
        json.dumps({"capacity": a.capacity, "runs": runs}, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
