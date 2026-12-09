"""Compare the CUDA page reader with dense attention at ragged page boundaries."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F

from .pages import Pages


@torch.inference_mode()
def verify(tiled=False):
    torch.manual_seed(93)
    lengths = [1, 15, 16, 17, 31, 32, 33, 127, 128, 129, 511, 1023, 1024]
    results = []
    for dim in [64, 128]:
        model = SimpleNamespace(
            cache=torch.empty(2, 2, 2, 1024, dim, device="cuda"),
            idx=range(1024),
            d=dim,
            g=2,
        )
        pool = Pages(model)
        pool.tiled = tiled
        pool.parallel = not tiled
        for trial in range(2):
            sizes = lengths if trial == 0 else lengths[::-1]
            jobs = [
                SimpleNamespace(slot=i, position=n - 1) for i, n in enumerate(sizes)
            ]
            sources = []
            for job, n in zip(jobs, sizes, strict=True):
                data = torch.randn(2, 2, 2, n, dim, device="cuda")
                sources.append(data)
                for i, page in enumerate(pool.ensure(job.slot, n)):
                    page.fill_(float("nan"))
                    part = data[:, :, :, 16 * i : 16 * (i + 1)]
                    page[:, :, :, : part.shape[3]].copy_(part)
            pool.prepare(jobs, torch.tensor([j.position for j in jobs], device="cuda"))
            query = torch.randn(len(jobs), 14, dim, device="cuda")
            for layer in range(2):
                keys, values = torch.stack(
                    [x[layer, :, :, -1] for x in sources]
                ).unbind(1)
                # Poison the destination so a missing append cannot pass by reading old KV.
                for destination in pool.destinations:
                    destination[layer].fill_(float("nan"))
                actual = pool.attention(layer, query, keys, values)
                for destination, key, value in zip(
                    pool.destinations, keys, values, strict=True
                ):
                    torch.testing.assert_close(
                        destination[layer, 0], key, rtol=0, atol=0
                    )
                    torch.testing.assert_close(
                        destination[layer, 1], value, rtol=0, atol=0
                    )
                expected = []
                for q, data in zip(query, sources, strict=True):
                    k, v = data[layer].repeat_interleave(7, dim=1).unbind()
                    expected.append(F.scaled_dot_product_attention(q[:, None, :], k, v))
                expected = torch.stack(expected)
                torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-5)
                results.append(
                    {
                        "dim": dim,
                        "trial": trial,
                        "layer": layer,
                        "max_abs": float((actual - expected).abs().max()),
                    }
                )
            for job in jobs:
                pool.release(job.slot)
        if pool.live or pool.reuses == 0:
            raise RuntimeError("Page recycling failed")
    return {
        "device": torch.cuda.get_device_name(),
        "lengths": lengths,
        "results": results,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("local-page-check.json"))
    parser.add_argument("--tiled", action="store_true")
    args = parser.parse_args()
    args.out.write_text(json.dumps(verify(args.tiled), indent=2) + "\n")
