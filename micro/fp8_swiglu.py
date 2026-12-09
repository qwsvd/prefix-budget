"""Compare fused and separate SwiGLU gate/up on actual checkpoint weights."""

import argparse
import json
import statistics
from pathlib import Path

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from .fp8_block import project, read_projection


@triton.jit
def gate_up(
    X,
    Gate,
    Up,
    XS,
    GS,
    US,
    Out,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    i = tl.program_id(0) * BM + tl.arange(0, BM)
    valid_i = tl.minimum(i, M - 1)
    j = tl.program_id(1) * BN + tl.arange(0, BN)
    k = tl.arange(0, BK)
    gate_acc = tl.full((BM, BN), 0, tl.float32)
    up_acc = tl.full((BM, BN), 0, tl.float32)
    group = (j // BK) * (K // BK)
    for block in range(K // BK):
        column = k + block * BK
        a = tl.load(X + valid_i[:, None] * K + column[None, :])
        offset = j[None, :] * K + column[:, None]
        g = tl.load(Gate + offset)
        u = tl.load(Up + offset)
        x_scale = tl.load(XS + valid_i * (K // BK) + block)
        g_scale = tl.load(GS + group + block)
        u_scale = tl.load(US + group + block)
        gate_acc += tl.dot(a, g) * x_scale[:, None] * g_scale[None, :]
        up_acc += tl.dot(a, u) * x_scale[:, None] * u_scale[None, :]
    result = gate_acc * tl.sigmoid(gate_acc) * up_acc
    tl.store(Out + i[:, None] * N + j[None, :], result, i[:, None] < M)


def samples(operations, captured=False):
    repeats = 16
    graphs = {}
    for name, op in operations.items():
        for _ in range(5):
            op()
        if captured:
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                for _ in range(repeats):
                    op()
            graphs[name] = graph
    result = {name: [] for name in operations}
    modes = list(operations)
    for trial in range(12):
        for name in modes[:: 1 if trial % 2 == 0 else -1]:
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            if captured:
                graphs[name].replay()
            else:
                for _ in range(repeats):
                    operations[name]()
            end.record()
            end.synchronize()
            result[name].append(start.elapsed_time(end) * 1000 / repeats)
    return result


def measure_shape(m, gate, up, gs, us):
    n, k = gate.shape
    x = torch.randn(m, k // 128, 128, device="cuda")
    xs = (x.abs().amax(dim=-1) / 448).clamp_min(1e-10)
    xq = (x / xs[..., None]).to(torch.float8_e4m3fn)
    buffers = [torch.empty(m, n, device="cuda") for _ in range(3)]
    grid = (triton.cdiv(m, 16), n // 64)
    shape = (m, n, k, 16, 64, 128)

    def separate():
        project[grid](xq, gate, xs, gs, buffers[0], *shape)
        project[grid](xq, up, xs, us, buffers[1], *shape)
        return F.silu(buffers[0]) * buffers[1]

    def fused():
        gate_up[grid](xq, gate, up, xs, gs, us, buffers[2], *shape)
        return buffers[2]

    baseline, actual = separate(), fused()
    torch.testing.assert_close(actual, baseline, rtol=2e-5, atol=2e-5)
    operations = {"separate": separate, "fused": fused}
    timings = {
        mode: samples(operations, captured=mode == "graph")
        for mode in ("eager", "graph")
    }
    return {
        "rows": m,
        "max_abs": float((actual - baseline).abs().max()),
        "samples_us": timings,
        "median_us": {
            mode: {name: statistics.median(values) for name, values in timed.items()}
            for mode, timed in timings.items()
        },
    }


@torch.inference_mode()
def measure(shard):
    torch.manual_seed(41)
    _, gate, gs = read_projection(shard, "gate")
    _, up, us = read_projection(shard, "up")
    n, k = gate.shape
    if (
        gate.shape != up.shape
        or n % 128
        or k % 128
        or gs.shape != (n // 128, k // 128)
        or us.shape != gs.shape
    ):
        raise ValueError(
            "Expected matching gate and up projections with 128x128 scales"
        )
    runs = [measure_shape(m, gate, up, gs, us) for m in (1, 17, 64)]
    return {
        "device": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "triton": triton.__version__,
        "shard": shard.name,
        "shape": [n, k],
        "runs": runs,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("shard", type=Path)
    parser.add_argument("--out", type=Path, default=Path("local-fp8-swiglu.json"))
    args = parser.parse_args()
    args.out.write_text(json.dumps(measure(args.shard), indent=2) + "\n")
