"""Select a queue budget on earlier bursts and score later bursts."""

import argparse
import json
from pathlib import Path


def score(trials, target):
    rows = [r for trial in trials for r in trial]
    if not rows or any(r["status"] not in (200, 503) for r in rows):
        raise ValueError("Expected completed or rejected arrivals")
    ok = [r for r in rows if r["status"] == 200]
    return {
        "offered": len(rows),
        "on_time": sum(r["arrival_ms"][0] <= target for r in ok),
        "rejected": len(rows) - len(ok),
    }


def evaluate(report, target, cap):
    if target <= 0 or not 0 <= cap <= 100:
        raise ValueError("Invalid target or rejection percentage")
    runs = report["runs"]
    if any(len(v) != 4 or any(len(t) != 24 for t in v) for v in runs.values()):
        raise ValueError("Expected four complete 24-request bursts per policy")
    train = {k: score(v[:2], target) for k, v in runs.items()}
    allowed = [k for k, s in train.items() if 100 * s["rejected"] <= cap * s["offered"]]
    selected = min(
        allowed,
        key=lambda k: (-train[k]["on_time"], train[k]["rejected"], int(k)),
        default=None,
    )
    test = {k: score(v[2:], target) for k, v in runs.items()}
    return {
        "interval_ms": report["interval_ms"],
        "target_ms": target,
        "max_reject_pct": cap,
        "train": train,
        "selected_queue_ms": int(selected) if selected is not None else None,
        "test": test,
        "test_cap_met": None
        if selected is None
        else 100 * test[selected]["rejected"] <= cap * test[selected]["offered"],
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reports", type=Path, nargs="+")
    p.add_argument("--target-ms", type=int, default=400)
    p.add_argument("--max-reject-pct", type=int, default=10)
    a = p.parse_args()
    print(
        json.dumps(
            [
                evaluate(json.loads(path.read_text()), a.target_ms, a.max_reject_pct)
                for path in a.reports
            ],
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
