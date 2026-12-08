"""CUDA Graph timing for a single layer with fixed, already-resident page tables."""

import argparse
import json
import statistics
from pathlib import Path
from types import SimpleNamespace

import torch

from .pages import Pages


@torch.inference_mode()
def measure(batch, length):
    model = SimpleNamespace(
        cache=torch.zeros(1, 2, 2, 1024, 64, device="cuda"), idx=range(1024), d=64, g=2
    )
    pool = Pages(model)
    jobs = [SimpleNamespace(slot=i, position=length - 1) for i in range(batch)]
    pool.prepare(jobs, torch.full((batch,), length - 1, device="cuda"))
    for pages in pool.live.values():
        for page in pages:
            page.normal_()
    q, k, v = [torch.randn(batch, h, 64, device="cuda") for h in (14, 2, 2)]
    graphs = {}
    outputs = {}
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for mode in ["separate", "fused", "parallel"]:
            pool.fused = mode != "separate"
            pool.parallel = mode == "parallel"
            for _ in range(5):
                pool.attention(0, q, k, v)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                for _ in range(32):
                    outputs[mode] = pool.attention(0, q, k, v)
            graphs[mode] = graph
            graph.replay()
        torch.testing.assert_close(outputs["separate"], outputs["fused"])
        torch.testing.assert_close(
            outputs["fused"], outputs["parallel"], rtol=2e-5, atol=2e-5
        )
        samples = {mode: [] for mode in graphs}
        for trial in range(12):
            for mode in list(graphs)[:: 1 if trial % 2 == 0 else -1]:
                start = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                start.record()
                graphs[mode].replay()
                end.record()
                end.synchronize()
                samples[mode].append(start.elapsed_time(end) * 1000 / 32)
    medians = {k: statistics.median(v) for k, v in samples.items()}
    return {
        "batch": batch,
        "length": length,
        "samples_us": samples,
        "median_us": medians,
        "parallel_speedup": medians["fused"] / medians["parallel"],
        "speedup": medians["separate"] / medians["fused"],
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=Path("local-kernels.json"))
    args = p.parse_args()
    torch.manual_seed(31)
    report = {
        "device": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "runs": [measure(b, n) for b in (1, 4, 8) for n in (16, 128, 512, 1024)],
    }
    args.out.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
