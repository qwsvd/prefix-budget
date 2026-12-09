"""CUDA Graph timing for a single layer with fixed, already-resident page tables."""

import argparse
import json
import statistics
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F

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
    # Materialize the identical history once, outside both timed paths.
    history = torch.stack([torch.cat(pool.live[i], dim=3) for i in range(batch)])
    keys, values = history[:, 0, :, :, :length].unbind(1)
    keys, values = keys.contiguous(), values.contiguous()

    def step(mode):
        if mode in ("sdpa_gqa", "sdpa_grouped"):
            keys[:, :, -1].copy_(k)
            values[:, :, -1].copy_(v)
            if mode == "sdpa_gqa":
                return F.scaled_dot_product_attention(
                    q.unsqueeze(2), keys, values, enable_gqa=True
                )
            # Seven queries share one KV head. All see the same history.
            grouped = q.view(batch, 2, 7, 64)
            return F.scaled_dot_product_attention(grouped, keys, values).reshape(
                batch, 14, 1, 64
            )
        pool.fused = mode != "separate"
        pool.parallel = mode == "parallel"
        pool.tiled = mode == "tiled"
        return pool.attention(0, q, k, v)

    graphs = {}
    outputs = {}
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for mode in [
            "separate",
            "fused",
            "parallel",
            "tiled",
            "sdpa_gqa",
            "sdpa_grouped",
        ]:
            for _ in range(5):
                step(mode)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                for _ in range(32):
                    outputs[mode] = step(mode)
            graphs[mode] = graph
            graph.replay()
        torch.testing.assert_close(outputs["separate"], outputs["fused"])
        torch.testing.assert_close(
            outputs["fused"], outputs["parallel"], rtol=2e-5, atol=2e-5
        )
        errors = {}
        for mode, output in outputs.items():
            torch.testing.assert_close(
                output, outputs["sdpa_grouped"], rtol=2e-5, atol=2e-5
            )
            errors[mode] = float((output - outputs["sdpa_grouped"]).abs().max())
        samples = {mode: [] for mode in graphs}
        for trial in range(18):
            order = list(graphs)
            offset = trial % len(order)
            for mode in order[offset:] + order[:offset]:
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
        "max_abs_vs_grouped": errors,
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
        "cuda": torch.version.cuda,
        "seed": 31,
        "calls_per_graph": 32,
        "runs": [measure(b, n) for b in (1, 4, 8) for n in (16, 128, 512, 1024)],
    }
    args.out.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
