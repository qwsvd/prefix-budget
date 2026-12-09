"""Measure resident BF16 KV capacity using Qwen2.5-7B cache geometry."""

import argparse
import json
import statistics
from pathlib import Path

import torch
import torch.nn.functional as F

LAYERS = 28
KV_HEADS = 4
QUERY_HEADS_PER_GROUP = 7
HEAD_DIM = 128


def cache_bytes(batch, history):
    return LAYERS * 2 * batch * KV_HEADS * history * HEAD_DIM * 2


@torch.inference_mode()
def measure(batch, history):
    shape = (LAYERS, 2, batch, KV_HEADS, history, HEAD_DIM)
    # Commit the entire footprint physically but time reads from one layer.
    before = torch.cuda.memory_allocated()
    free, _ = torch.cuda.mem_get_info()
    expected = cache_bytes(batch, history)
    if free < expected + 2**30:
        return {"batch": batch, "history": history, "skipped": "insufficient free VRAM"}
    cache = torch.zeros(shape, dtype=torch.bfloat16, device="cuda")
    allocated = torch.cuda.memory_allocated() - before
    keys, values = cache[0]
    keys.normal_(std=0.3)
    values.normal_(std=0.3)
    query = torch.randn(
        batch,
        KV_HEADS,
        QUERY_HEADS_PER_GROUP,
        HEAD_DIM,
        dtype=torch.bfloat16,
        device="cuda",
    )

    def attention():
        return F.scaled_dot_product_attention(query, keys, values)

    actual = attention()
    # Independently evaluate one query head against the full history.
    logits = (keys[0, 0].float() @ query[0, 0, 0].float()) / HEAD_DIM**0.5
    expected_head = logits.softmax(0) @ values[0, 0].float()
    torch.testing.assert_close(
        actual[0, 0, 0].float(), expected_head, atol=5e-4, rtol=2e-2
    )

    for _ in range(5):
        attention()
    samples = []
    for _ in range(12):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(8):
            attention()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end) / 8)
    return {
        "batch": batch,
        "history": history,
        "cache_bytes": expected,
        "allocated_bytes": allocated,
        "max_abs_error": float((actual[0, 0, 0].float() - expected_head).abs().max()),
        "samples_ms": samples,
        "median_ms": statistics.median(samples),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("local-kv-capacity.json"))
    args = parser.parse_args()
    torch.manual_seed(41)
    runs = []
    for history in (1024, 8192, 32768):
        for batch in (1, 8, 32):
            runs.append(measure(batch, history))
            torch.cuda.empty_cache()
    report = {
        "device": torch.cuda.get_device_name(),
        "total_bytes": torch.cuda.get_device_properties(0).total_memory,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "runs": runs,
    }
    args.out.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
