"""Exercise graph replay across changing page addresses and ragged positions."""

import argparse
import json
from pathlib import Path

import torch

from .batch import Decoder, Job
from .qwen import Qwen


@torch.inference_mode()
def verify(root):
    torch.manual_seed(71)
    model = Qwen(root, 1024, device="cuda")
    model.pack_projections()
    decoder = Decoder(model, 4, paged=True)
    pages = decoder.pages
    pages.tiled = True
    graphs = {}
    cases = []
    for step, lengths in enumerate(
        (
            [16, 17],
            [128],
            [1024, 129],
            [1, 15, 32, 511],
            [17],
            [2, 1],
            [513, 33, 128, 1023],
        )
    ):
        jobs = []
        for i, length in enumerate(lengths):
            slot = (step - i) % 4
            jobs.append(
                Job([], 1, slot=slot, position=length - 1, token=100 + step * 4 + i)
            )
            for page in pages.ensure(slot, length):
                page.normal_(std=0.1)
        decoder.graphs = None
        expected = decoder.step(jobs)
        writes = [t.clone() for t in pages.destinations]
        for t in pages.destinations:
            t.fill_(float("nan"))
        decoder.graphs = graphs
        actual = decoder.step(jobs)
        if actual != expected:
            raise RuntimeError("Graph token mismatch")
        for target, reference in zip(pages.destinations, writes, strict=True):
            torch.testing.assert_close(target, reference, rtol=0, atol=0)
        cases.append({"lengths": lengths, "tokens": actual})
        for job in jobs:
            pages.release(job.slot)
    if pages.live or not pages.reuses or len(graphs) != 3:
        raise RuntimeError("Unexpected graph or page lifecycle")
    return {
        "device": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "cases": cases,
        "captures": len(graphs),
        "replays": dict(decoder.replays),
        "page_reuses": pages.reuses,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=Path(".weights"))
    parser.add_argument("--out", type=Path, default=Path("local-graph-check.json"))
    args = parser.parse_args()
    args.out.write_text(json.dumps(verify(args.weights), indent=2) + "\n")
