"""Summarize isolated startup trials without loading CUDA."""

import argparse
import json
import statistics
from pathlib import Path


def summarize(report):
    result = {}
    for mode in ("eager", "lazy", "prewarm"):
        rows = []
        for run in report["runs"]:
            if run["mode"] != mode:
                continue
            first, second = run["bursts"]
            before = run["before"]["allocated"]
            rows.append(
                {
                    "setup_ms": run["setup_ms"],
                    "first_ms": first["ms"],
                    "setup_plus_first_ms": run["setup_ms"] + first["ms"],
                    "second_ms": second["ms"],
                    "ready_extra_mib": (run["ready"]["allocated"] - before) / 2**20,
                    "after_extra_mib": (second["memory"]["allocated"] - before) / 2**20,
                    "peak_extra_mib": (second["memory"]["peak"] - before) / 2**20,
                    "reserved_mib": second["memory"]["reserved"] / 2**20,
                }
            )
        if not rows:
            raise ValueError(f"Missing mode {mode}")
        result[mode] = {
            key: statistics.median(row[key] for row in rows) for key in rows[0]
        }
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("report", type=Path)
    print(
        json.dumps(summarize(json.loads(p.parse_args().report.read_text())), indent=2)
    )
