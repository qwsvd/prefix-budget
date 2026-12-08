"""Physical KV reuse on controlled token IDs, separate from trace simulation."""

import argparse
import json
import statistics
import time
from pathlib import Path

import torch

from cachelab.data import Request
from cachelab.learn import score, widths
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


def run(net, rows, ids, limits):
    cache = Cache(CAP)
    tensors = {}
    logits = []
    reused = 0
    start = time.perf_counter()
    for row, tokens, k in zip(rows, ids, limits):
        n = cache.lookup(row.path)
        for i, key in enumerate(row.path[:n]):
            net.cache[:, :, :, i * BLOCK : (i + 1) * BLOCK].copy_(tensors[key])
        net.pos = n * BLOCK
        reused += net.pos
        logits.append(net.forward(tokens[net.pos :], last=True))
        cache.publish(row.path[:k])
        tensors = {key: v for key, v in tensors.items() if key in cache.live}
        for i, key in enumerate(row.path[:k]):
            if key in cache.live and key not in tensors:
                tensors[key] = net.cache[:, :, :, i * BLOCK : (i + 1) * BLOCK].clone()
    return torch.cat(logits), reused, (time.perf_counter() - start) * 1000


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--weights", type=Path, default=Path(".weights"))
    p.add_argument("--out", type=Path, default=Path("local-micro.json"))
    a = p.parse_args()
    if not all(valid(a.weights / k, v) for k, v in HASH.items()):
        raise ValueError("Run python -m micro.fetch")
    torch.set_num_threads(4)
    net = Qwen(a.weights, 97)
    rows, ids = workload()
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
        "block_tokens": BLOCK,
        "capacity": CAP,
        "requests": len(rows),
        "input_tokens": sum(map(len, ids)),
        "runs": {k: [] for k in plans},
    }
    modes = list(plans)
    ref = None
    for i in range(4):
        for mode in modes[i:] + modes[:i]:
            logits, hits, ms = run(net, rows, ids, plans[mode])
            if ref is None:
                ref = logits
            err = float((ref - logits).abs().max())
            if not torch.equal(ref.argmax(-1), logits.argmax(-1)) or err > 0.01:
                raise RuntimeError(f"Logit mismatch {mode} {err}")
            report["runs"][mode].append(
                {
                    "ms": ms,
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
