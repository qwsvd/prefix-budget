"""Arrival-only features. Future labels are confined to the training partition."""

import math
from collections import OrderedDict

import numpy as np

NAMES = [
    "bias",
    "log_count",
    "log_gap",
    "log_depth",
    "relative_depth",
    "log_length",
    "parent_log_count",
]
HORIZON = 128
HISTORY = 65536


def features(rows):
    history = OrderedDict()
    for i, r in enumerate(rows):
        result = []
        parent_count = 0
        for j, key in enumerate(r.path, 1):
            count, last = history.pop(key, (0, i - 4096))
            result.append(
                [
                    1.0,
                    math.log1p(count),
                    math.log1p(min(i - last, 4096)),
                    math.log(j),
                    j / len(r.path),
                    math.log1p(len(r.path)),
                    math.log1p(parent_count),
                ]
            )
            history[key] = (count + 1, i)
            parent_count = count
            if len(history) > HISTORY:
                history.popitem(last=False)
        yield result


def targets(rows, horizon=HORIZON):
    nxt = {}
    out = []
    for i in reversed(range(len(rows))):
        y = []
        for key in rows[i].path:
            y.append(int(nxt.get(key, len(rows) + horizon) - i <= horizon))
            nxt[key] = i
        if i + horizon < len(rows):
            out.append(y)
    return list(reversed(out))


def fit(rows):
    labels = targets(rows)
    x = np.array(
        [v for i, group in enumerate(features(rows)) if i < len(labels) for v in group]
    )
    y = np.array([v for group in labels for v in group])
    if not len(y):
        raise ValueError("Need more training events")
    w = np.zeros(x.shape[1])
    reg = np.eye(len(w)) * 0.001

    def objective(z):
        logits = x @ z
        return float((np.logaddexp(0, logits) - y * logits).mean() + z @ reg @ z / 2)

    losses = [objective(w)]
    for _ in range(30):
        p = 1 / (1 + np.exp(-np.clip(x @ w, -60, 60)))
        g = x.T @ (p - y) / len(y) + reg @ w
        h = (x.T * (p * (1 - p))) @ x / len(y) + reg
        step = np.linalg.solve(h, g)
        scale = 1.0
        while scale > 1e-7 and objective(w - scale * step) > losses[-1]:
            scale *= 0.5
        if scale <= 1e-7:
            break
        w -= scale * step
        losses.append(objective(w))
        if losses[-2] - losses[-1] < 1e-10:
            break
    return {
        "features": NAMES,
        "weights": w.tolist(),
        "examples": len(y),
        "positive": int(y.sum()),
        "loss": losses,
        "horizon": HORIZON,
        "history": HISTORY,
    }


def iter_scores(rows, model):
    if model["features"] != NAMES:
        raise ValueError("Feature mismatch")
    w = model["weights"]
    for group in features(rows):
        probs = []
        for v in group:
            z = sum(a * b for a, b in zip(w, v))
            probs.append(1 / (1 + math.exp(-max(-60, min(60, z)))))
        second = next((i for i, v in enumerate(group) if not v[1]), len(group))
        yield second, probs


def score(rows, model):
    return list(iter_scores(rows, model))


def online_widths(rows, model, policy):
    if policy in ("none", "always"):
        for row in rows:
            yield len(row.path) if policy == "always" else 0
    elif policy == "second":
        history = OrderedDict()
        for row in rows:
            n = len(row.path)
            for i, key in enumerate(row.path):
                if key not in history:
                    n = min(n, i)
                history[key] = None
                history.move_to_end(key)
                if len(history) > HISTORY:
                    history.popitem(last=False)
            yield n
    elif policy == "learned":
        for _, probs in iter_scores(rows, model):
            yield next(
                (i for i, s in enumerate(probs) if s < model["threshold"]), len(probs)
            )
    else:
        raise ValueError(policy)


def widths(scores, policy, threshold=0.5):
    if policy == "always":
        return [len(p) for _, p in scores]
    if policy == "second":
        return [k for k, _ in scores]
    if policy != "learned":
        raise ValueError(policy)
    return [
        next((i for i, s in enumerate(p) if s < threshold), len(p)) for _, p in scores
    ]
