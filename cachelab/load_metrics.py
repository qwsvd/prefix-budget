"""Dependency-free metrics for streaming load generators."""

import argparse
import math


def nearest_rank(samples, percentile):
    if not samples:
        return None
    ordered = sorted(samples)
    return ordered[(percentile * len(ordered) + 99) // 100 - 1]


def positive_ms(text):
    value = float(text)
    if not math.isfinite(value) or value <= 0:
        raise argparse.ArgumentTypeError(
            "Expected a positive finite number of milliseconds"
        )
    return value
