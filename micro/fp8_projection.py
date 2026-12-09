"""Compare FP8 and BF16 execution of one projection on CUDA."""

import argparse
import json
import statistics
from pathlib import Path

import torch


@torch.inference_mode()
def measure():
    torch.manual_seed(63)
    device = "cuda"
    dtype = torch.float8_e4m3fn
    scale = torch.ones(1, device=device)
    weights = (torch.randn(17408, 5120, device=device) * 0.1).to(dtype)
    reference_weights = weights.to(torch.bfloat16)
    results = []
    for rows in (1, 32, 256):
        inputs = (torch.randn(rows, 5120, device=device) * 0.1).to(dtype)
        reference_inputs = inputs.to(torch.bfloat16)

        def fp8(inputs=inputs):
            return torch._scaled_mm(
                inputs,
                weights.t(),
                scale_a=scale,
                scale_b=scale,
                out_dtype=torch.bfloat16,
            )

        def bf16(reference_inputs=reference_inputs):
            return reference_inputs @ reference_weights.t()

        actual, expected = fp8(), bf16()
        torch.testing.assert_close(actual, expected, rtol=0.01, atol=0.015)
        modes = [("fp8", fp8), ("bf16", bf16)]
        for _, call in modes:
            for _ in range(8):
                call()
        samples = {name: [] for name, _ in modes}
        for trial in range(12):
            for name, call in modes[:: 1 if trial % 2 == 0 else -1]:
                start = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                start.record()
                for _ in range(16):
                    call()
                end.record()
                end.synchronize()
                samples[name].append(start.elapsed_time(end) * 1000 / 16)
        results.append(
            {
                "rows": rows,
                "max_abs_error": float((actual.float() - expected.float()).abs().max()),
                "samples_us": samples,
                "median_us": {k: statistics.median(v) for k, v in samples.items()},
            }
        )
    return {
        "device": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "input_columns": 5120,
        "output_columns": 17408,
        "runs": results,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("local-fp8.json"))
    args = parser.parse_args()
    args.out.write_text(json.dumps(measure(), indent=2) + "\n")
