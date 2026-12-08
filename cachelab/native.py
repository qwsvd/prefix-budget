"""Differential replay against Python. Exclude parsing and admission scoring on both sides."""

import argparse
import json
import platform
import statistics
import subprocess
import time
from pathlib import Path

from .bench import CAPS, POLICIES, save
from .data import HASH, fetch, read
from .learn import score, widths
from .replay import replay


def native(binary, rows, limits, configs, repeats):
    lines = [f"{len(rows)} {len(configs)} {repeats}"]
    for r, k in zip(rows, limits, strict=True):
        lines.append(" ".join(map(str, (r.time, k, len(r.path), *r.path))))
    lines.extend(f"{c} {d}" for c, d in configs)
    proc = subprocess.run(
        [str(Path(binary).resolve())],
        input="\n".join(lines) + "\n",
        text=True,
        capture_output=True,
        check=False,
    )
    if proc.returncode:
        raise RuntimeError(proc.stderr)
    return [json.loads(line) for line in proc.stdout.splitlines()]


def check(ref, actual):
    for key in ("evictions", "peak_blocks", "per_request"):
        if ref[key] != actual[key]:
            raise ValueError(f"Native mismatch in {key}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("binary")
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--out", default="local-native.json")
    a = p.parse_args()
    if a.repeats < 1:
        p.error("positive repeats required")
    fetch()
    model = json.loads(Path("docs/model.json").read_text())
    configs = [(c, d) for d in (0, 1000) for c in CAPS]
    report = {
        "system": platform.system(),
        "python": platform.python_version(),
        "comparisons": 0,
        "runs": [],
    }
    for name in HASH:
        rows = read(f"raw/{name}.jsonl")
        if name == "conversation":
            rows = rows[len(rows) * 4 // 5 :]
        scores = score(rows, model)
        for policy in POLICIES:
            limits = widths(scores, policy, model["threshold"])
            actual = native(a.binary, rows, limits, configs, a.repeats)
            for (cap, delay), result in zip(configs, actual, strict=True):

                def reference(rows=rows, limits=limits, cap=cap, delay=delay):
                    return replay(rows, limits, cap, delay, detail=True)

                check(reference(), result)
                result.pop("per_request")
                samples = []
                for _ in range(a.repeats):
                    start = time.perf_counter_ns()
                    ref = reference()
                    samples.append(time.perf_counter_ns() - start)
                ns = statistics.median(result["elapsed_ns"])
                report["comparisons"] += len(rows)
                report["runs"].append(
                    dict(
                        trace=name,
                        policy=policy,
                        blocks=cap,
                        delay=delay,
                        requests=len(rows),
                        hit_tokens=ref["hit_tokens"],
                        python_ns=samples,
                        speedup=statistics.median(samples) / ns,
                        requests_s=len(rows) * 1e9 / ns,
                        **result,
                    )
                )
            print(name, policy, "matched", flush=True)
    save(a.out, report)


if __name__ == "__main__":
    main()
