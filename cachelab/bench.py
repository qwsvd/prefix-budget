import argparse
import json
from pathlib import Path

from .data import HASH, REV, fetch, read
from .learn import fit, score, widths
from .replay import replay

CAPS = [64, 128, 256, 512, 1024, 2048, 4096, 8192]
POLICIES = ["always", "second", "learned"]


def tune(rows, model):
    scores = score(rows, model)
    trials = []
    for threshold in [0, 0.01, 0.025, 0.05, 0.1, 0.2, 0.35, 0.5, 0.7, 0.9]:
        k = widths(scores, "learned", threshold)
        hits = sum(replay(rows, k, c)["hit_tokens"] for c in [512, 2048])
        trials.append({"threshold": threshold, "hits_sum": hits})
    model["validation"] = trials
    model["threshold"] = max(trials, key=lambda x: x["hits_sum"])["threshold"]


def experiment(rows, model, caps, delays):
    scores = score(rows, model)
    limits = {p: widths(scores, p, model["threshold"]) for p in POLICIES}
    out = {"requests": len(rows), "tokens": sum(r.tokens for r in rows), "runs": []}
    for delay in delays:
        ceiling = replay(rows, limits["always"], sum(limits["always"]), delay)[
            "hit_fraction"
        ]
        for cap in caps:
            for p in POLICIES:
                result = replay(rows, limits[p], cap, delay)
                out["runs"].append(
                    dict(delay=delay, blocks=cap, policy=p, unlimited=ceiling, **result)
                )
    return out


def save(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2) + "\n", encoding="utf8")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--trace", type=Path)
    p.add_argument("--out", default="local-report.json")
    p.add_argument("--blocks", type=int, nargs="+", default=CAPS)
    p.add_argument("--delay", type=int, nargs="+", default=[0, 1000])
    a = p.parse_args()
    if a.trace:
        model = json.loads(Path("docs/model.json").read_text())
        save(a.out, {"custom": experiment(read(a.trace), model, a.blocks, a.delay)})
        return
    fetch()
    rows = read("raw/conversation.jsonl")
    i, j = len(rows) * 3 // 5, len(rows) * 4 // 5
    model = fit(rows[:i])
    tune(rows[i:j], model)
    model.update(revision=REV, sha256=HASH, train_requests=i, validation_requests=j - i)
    save("docs/model.json", model)
    print("Frozen threshold", model["threshold"], flush=True)
    report = {}
    for name in HASH:
        test = rows[j:] if name == "conversation" else read(f"raw/{name}.jsonl")
        report[name] = experiment(test, model, a.blocks, a.delay)
        print(name, len(test), flush=True)
    save("docs/report.json", report)


if __name__ == "__main__":
    main()
