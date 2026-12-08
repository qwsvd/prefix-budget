"""Physical KV reuse on controlled token IDs, separate from trace simulation."""

import argparse
import json
import statistics
import time
from pathlib import Path

import torch

from cachelab.data import Request, fetch, read
from cachelab.learn import online_widths, score, widths
from cachelab.replay import Cache

from .fetch import HASH, valid
from .qwen import Qwen

BLOCK = 32
CAP = 6


def workload():
    rows = []
    ids = []
    for i, key in enumerate([1, 1, 2, 3, 1, 4, 5, 1, 6, 7, 1, 8, 9, 1, 1, 1]):
        # Different first token separates branches. Last token always needs a forward pass.
        tokens = [1000 + key] + [2000 + j for j in range(95)] + [3000 + i]
        ids.append(tokens)
        rows.append(Request(i, len(tokens), tuple(key * 3 + j for j in range(3))))
    return rows, ids


def tool_workload():
    # Preserve prefix equality and order, compress each full block to eight IDs.
    # A unique final token forces at least one forward position per request.
    fetch()
    rows = read("raw/toolagent.jsonl")[:128]
    ids = [
        [token for key in r.path for token in [1000 + key] * 8] + [10000 + i]
        for i, r in enumerate(rows)
    ]
    if max(max(r.path, default=0) for r in rows) >= 9000:
        raise ValueError("Unexpected prefix ID range")
    return rows, ids


def run(net, rows, ids, limits, block=BLOCK, capacity=CAP):
    cache = Cache(capacity)
    tensors = {}
    logits = []
    reused = 0
    gpu = net.device == "cuda"
    if gpu:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    latencies = []
    decisions = iter(limits)
    for row, tokens in zip(rows, ids, strict=True):
        tick = time.perf_counter()
        k = next(decisions)
        n = cache.lookup(row.path)
        for i, key in enumerate(row.path[:n]):
            net.cache[:, :, :, i * block : (i + 1) * block].copy_(tensors[key])
        net.pos = n * block
        reused += net.pos
        logits.append(net.forward(tokens[net.pos :], last=True))
        cache.publish(row.path[:k])
        tensors = {key: v for key, v in tensors.items() if key in cache.live}
        for i, key in enumerate(row.path[:k]):
            if key in cache.live and key not in tensors:
                tensors[key] = net.cache[:, :, :, i * block : (i + 1) * block].clone()
        if gpu:
            torch.cuda.synchronize()
        latencies.append((time.perf_counter() - tick) * 1000)
    output = torch.cat(logits)
    if gpu:
        torch.cuda.synchronize()
    ms = (time.perf_counter() - start) * 1000
    return (
        output.cpu(),
        reused,
        ms,
        torch.cuda.max_memory_allocated() if gpu else None,
        latencies,
    )


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--weights", type=Path, default=Path(".weights"))
    p.add_argument("--out", type=Path, default=Path("local-micro.json"))
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument(
        "--online",
        action="store_true",
        help="Include per-request admission decisions in timing",
    )
    p.add_argument(
        "--workload", choices=["controlled", "tool-prefix"], default="controlled"
    )
    a = p.parse_args()
    if not all(valid(a.weights / k, v) for k, v in HASH.items()):
        raise ValueError("Run python -m micro.fetch")
    torch.set_num_threads(4)
    if a.device == "cuda" and not torch.cuda.is_available():
        p.error("CUDA unavailable in this Python environment")
    if a.workload == "tool-prefix":
        rows, ids = tool_workload()
        block, capacity = 8, 128
    else:
        rows, ids = workload()
        block, capacity = BLOCK, CAP
    net = Qwen(a.weights, max(map(len, ids)), device=a.device)
    model = json.loads(Path("docs/model.json").read_text())
    scores = score(rows, model)
    plans = {
        "none": [0] * len(rows),
        **{
            p: widths(scores, p, model["threshold"])
            for p in ["always", "second", "learned"]
        },
    }
    net.forward(ids[0], last=True)
    report = {
        "torch": torch.__version__,
        "threads": 4,
        "device": torch.cuda.get_device_name() if a.device == "cuda" else "cpu",
        "cuda": torch.version.cuda if a.device == "cuda" else None,
        "workload": a.workload,
        "online_admission": a.online,
        "block_tokens": block,
        "capacity": capacity,
        "requests": len(rows),
        "input_tokens": sum(map(len, ids)),
        "runs": {k: [] for k in plans},
    }
    modes = list(plans)
    for mode in modes:
        if list(online_widths(rows, model, mode)) != plans[mode]:
            raise RuntimeError("Online admission differs from replay")
    ref = None
    for i in range(4):
        for mode in modes[i:] + modes[:i]:
            limits = online_widths(rows, model, mode) if a.online else plans[mode]
            logits, hits, ms, peak, latencies = run(
                net, rows, ids, limits, block, capacity
            )
            if ref is None:
                ref = logits
            err = float((ref - logits).abs().max())
            if not torch.equal(ref.argmax(-1), logits.argmax(-1)) or not err <= 0.01:
                raise RuntimeError(f"Logit mismatch {mode} {err}")
            report["runs"][mode].append(
                {
                    "ms": ms,
                    "peak_allocated_bytes": peak,
                    "request_ms": latencies,
                    "reused": hits,
                    "max_abs_error": err,
                    "top1_matches": len(rows),
                }
            )
            print(i, mode, hits, round(ms), err, flush=True)
    report["median_ms"] = {
        k: statistics.median(x["ms"] for x in v) for k, v in report["runs"].items()
    }
    a.out.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
