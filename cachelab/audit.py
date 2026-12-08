"""Choose a policy on earlier traffic and audit it on later requests."""

import argparse
import json
from pathlib import Path

from .bench import POLICIES, save
from .data import read
from .learn import score, widths
from .replay import replay


def audit(rows, model, cap, delay):
    split = len(rows) // 2
    if split < 10:
        raise ValueError("Need at least 20 requests")
    scores = score(rows, model)
    limits = {p: widths(scores, p, model["threshold"]) for p in POLICIES}
    earlier = {
        p: replay(rows[:split], k[:split], cap, delay)["hit_fraction"]
        for p, k in limits.items()
    }
    chosen = max(earlier, key=earlier.get)
    # Replaying the full trace preserves pending writes and cache state at the split.
    later = {
        p: replay(rows, k, cap, delay, detail=True)["per_request"][split:]
        for p, k in limits.items()
    }
    tokens = [r.tokens for r in rows[split:]]
    windows = []
    for i in range(10):
        lo = i * len(tokens) // 10
        hi = (i + 1) * len(tokens) // 10
        total = sum(tokens[lo:hi])
        windows.append(
            {
                "requests": hi - lo,
                "tokens": total,
                "hits": {p: sum(h[lo:hi]) for p, h in later.items()},
            }
        )
    if not sum(tokens):
        raise ValueError("No tokens in evaluation half")
    rates = {p: sum(h) / sum(tokens) for p, h in later.items()}
    return {
        "blocks": cap,
        "delay": delay,
        "selection_requests": split,
        "evaluation_requests": len(tokens),
        "earlier": earlier,
        "chosen": chosen,
        "later": rates,
        "regret_pp": 100 * (max(rates.values()) - rates[chosen]),
        "windows": windows,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("trace", type=Path)
    p.add_argument("--blocks", type=int, default=2048)
    p.add_argument("--delay", type=int, default=0)
    p.add_argument("--out", default="local-audit.json")
    a = p.parse_args()
    model = json.loads(Path("docs/model.json").read_text())
    result = audit(read(a.trace), model, a.blocks, a.delay)
    save(a.out, result)
    print(result["chosen"], result["later"], "regret (pp)", result["regret_pp"])


if __name__ == "__main__":
    main()
