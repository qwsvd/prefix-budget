"""Verify a real Qwen block-scaled FP8 projection on CUDA."""

import argparse
import json
from pathlib import Path

import torch
import triton
import triton.language as tl


@triton.jit
def project(
    x,
    w,
    x_scale,
    w_scale,
    out,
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
    acc = tl.full((BM, BN), 0, tl.float32)
    for block in range(K // BK):
        column = k + block * BK
        a = tl.load(x + valid_i[:, None] * K + column[None, :])
        b = tl.load(w + j[None, :] * K + column[:, None])
        sa = tl.load(x_scale + valid_i * (K // BK) + block)
        sb = tl.load(w_scale + (j // BK) * (K // BK) + block)
        acc += tl.dot(a, b) * sa[:, None] * sb[None, :]
    tl.store(
        out + i[:, None] * N + j[None, :], acc, (i[:, None] < M) & (j[None, :] < N)
    )


def read_projection(shard, projection="gate"):
    # Read one projection and its scales from a checksum-verified shard.
    with shard.open("rb") as src:
        length = int.from_bytes(src.read(8), "little")
        if not 0 < length <= 16 * 2**20:
            raise ValueError("Invalid safetensors header size")
        header = json.loads(src.read(length))
        names = [
            key for key in header if key.endswith(f".mlp.{projection}_proj.weight")
        ]
        if len(names) != 1:
            raise ValueError(f"Expected one {projection} projection")
        name = names[0]

        def read(name, dtype, label):
            entry = header[name]
            start, end = entry["data_offsets"]
            if (
                entry["dtype"] != label
                or not 0 <= start < end <= shard.stat().st_size - 8 - length
            ):
                raise ValueError("Invalid projection entry")
            src.seek(8 + length + start)
            return (
                torch.frombuffer(bytearray(src.read(end - start)), dtype=dtype)
                .reshape(entry["shape"])
                .cuda()
            )

        weights = read(name, torch.float8_e4m3fn, "F8_E4M3")
        scales = read(name + "_scale_inv", torch.bfloat16, "BF16").float()
    return name, weights, scales


@torch.inference_mode()
def verify(shard):
    torch.manual_seed(42)
    torch.set_float32_matmul_precision("highest")
    name, weights, w_scales = read_projection(shard)
    n, k = weights.shape
    block = 128
    if n % block or k % block or w_scales.shape != (n // block, k // block):
        raise ValueError("Expected 128 by 128 scale blocks")
    dequantized = (
        weights.float().view(n // block, block, k // block, block)
        * w_scales[:, None, :, None]
    ).reshape(n, k)
    runs = []
    for rows in (1, 17, 64):
        activations = torch.randn(rows, k // block, block, device="cuda")
        x_scales = (activations.abs().amax(dim=-1) / 448).clamp_min(1e-10)
        fp8 = (activations / x_scales[..., None]).to(torch.float8_e4m3fn)
        reference = (fp8.float() * x_scales[..., None]).reshape(
            rows, k
        ) @ dequantized.t()
        output = torch.empty_like(reference)
        project[(triton.cdiv(rows, 16), triton.cdiv(n, 64))](
            fp8, weights, x_scales, w_scales, output, rows, n, k, 16, 64, block
        )
        torch.testing.assert_close(output, reference, atol=0.002, rtol=0.002)
        error = (output - reference).abs()
        runs.append(
            {
                "rows": rows,
                "max_abs": float(error.max()),
                "rmse": float(error.square().mean().sqrt()),
            }
        )
    return {
        "device": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "triton": triton.__version__,
        "shard": shard.name,
        "projection": name,
        "shape": [n, k],
        "scale_shape": list(w_scales.shape),
        "runs": runs,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("shard", type=Path)
    parser.add_argument("--out", type=Path, default=Path("local-fp8-block.json"))
    args = parser.parse_args()
    args.out.write_text(json.dumps(verify(args.shard), indent=2) + "\n")
