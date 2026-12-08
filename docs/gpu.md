# Physical GPU validation

[Controlled inputs](gpu.json) · [Tool-prefix inputs](gpu-tool.json) · [Benchmark code](../micro/run.py)

## Reproduce

Install a CUDA-enabled PyTorch build suitable for your driver in a separate Python environment. The recorded Windows environment used the CUDA 13.0 wheel from the [PyTorch package index](https://download.pytorch.org/whl/cu130/torch/). Then run from the repository root.

```sh
python -m pip install -r requirements.txt -r micro/requirements.txt
python -m micro.fetch
python -m micro.run --device cuda --online --out local-gpu.json
python -m micro.run --device cuda --online --workload tool-prefix --out local-tool.json
```

Both runs use the pinned Qwen2.5-0.5B-Instruct weights converted to FP32. The optional workload downloads the pinned Mooncake traces. The runner fails explicitly if CUDA is unavailable. Archive tests validate recorded metrics without needing a GPU.

## Two questions

**Can a cached forward pass preserve the next-token prediction?** For each input, compare the final vocabulary logits with the first uncached pass. Abort on any top-1 mismatch, nonfinite maximum error or absolute difference above 0.01. This checks one position per request. Multi-token generation and sampling remain untested.

**Does reuse pay for its overhead?** Each policy runs four times, rotating order. Every run starts with an empty cache. A single forward pass warms the model before the suite. Admission feature extraction and scoring happen lazily inside the timer. Each request restores cached tensors, computes the remaining suffix, publishes selected blocks and synchronizes CUDA. The timer starts before the admission decision. It includes Python dispatch, tensor copying and model execution. Whole-run time also includes concatenating logits. Transferring the final logits to CPU, parity checks, loading weights, constructing token IDs and preparing prefix IDs are outside the timer.

Peak memory is PyTorch peak allocated device bytes during the run. It includes weights, scratch memory, the active sequence buffer, cached tensors and retained logits used by the checker. CUDA driver allocations and unused allocator reservations are excluded. The native C++ replay benchmark is separate. This physical experiment uses the Python cache controller.

## Inputs and limitations

- Controlled inputs consist of 16 sequences of 97 synthetic IDs. Three 32-token blocks are eligible per sequence. Capacity is six blocks.
- Tool-prefix inputs use the first 128 tool requests in order. Each complete 512-token parent-qualified prefix block becomes eight copies of a unique token ID. A unique final token replaces the partial tail and forces computation. The total is 17,608 synthetic tokens. Capacity is 128 compressed blocks.
- The second workload preserves full-block equality and request order only. Original text, lengths, arrival timing, semantic content and output generation are unavailable or deliberately omitted. The first 128 requests are a convenience sample.
- Online here means scoring at arrival. Execution is sequential, batch one, with immediate publication. There is no HTTP server, contention or continuous batching. Request samples measure synchronized prefill and cache work. They cannot establish a production latency or cost improvement.
- Compare policies within one workload. Laptop thermals, desktop activity and GPU clocks can dominate small differences. Repeated requests and rotated trials are correlated.
