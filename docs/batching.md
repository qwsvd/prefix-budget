# Continuous decoding over HTTP

[Per-request observations](batch.json) · [Scheduler](../micro/batch.py) · [Comparison driver](../micro/compare.py)

Four HTTP clients share one GPU worker. The worker admits at most one queued prompt between decode steps. A prefill produces the first token and copies the prompt KV state into a free slot. Each subsequent forward pass advances all active sequences by one token. Completion, EOS or a detected disconnect makes the slot reusable. HTTP handlers drain separate output queues so socket writes can overlap GPU work.

Each slot has its own position and rotary embedding offset. Attention masks hide positions beyond each sequence's valid length, including stale values from earlier occupants. The decoder gathers active slots up to the longest current sequence and expands grouped KV heads. This adds memory traffic. Storage is dense and preallocated for 1,024 tokens per slot, approximately 24 MiB per slot for this FP32 model. The C++ prefix index manages shared prompt residency separately.

## Run

Follow the [service build instructions](service.md). On Windows use the path of the compiled prefix_cache.dll in place of the Linux library path.

```sh
python -m micro.serve --library build/libprefix_cache.so --batch-size 4 --policy always
python -m micro.compare --library build/libprefix_cache.so --out local-batch.json
```

The comparison starts its own loopback server. The default service uses serialized execution. Passing a batch size from 1 through 16 enables the worker. A detected client write failure signals cancellation. The worker checks cancellation at iteration boundaries. An internal worker failure ends affected streams and requires restarting the service.

## Experiment

Qwen2.5-0.5B-Instruct, FP32, RTX 3060 Laptop GPU, four closed-loop clients, always-admit cache, 32 shared blocks. Eight synthetic prompts vary in length and request 4–12 generated tokens. Four trials alternate execution order. Each measured run starts with empty shared cache metadata. Both paths must reproduce every token of the uncached serial reference. The continuous runs record the number of forward passes at each active batch size.

| Client metric | Serialized | Continuous |
|---|---:|---:|
| Output tokens/s | 28.14 | 58.40 |
| Completed requests/s | 3.69 | 7.66 |
| Median first token | 823 ms | 116 ms |
| P95 first token | 977 ms | 286 ms |
| P95 inter-token gap | 42 ms | 85 ms |
| P95 completion | 1,265 ms | 774 ms |

Throughput uses total completed work divided by summed trial duration. Percentiles pool client observations within each mode. Queue wait ends at lock acquisition for serial execution and at prefill admission for continuous execution.

The improvement includes scheduling, batched matrix operations and asynchronous socket delivery. The experiment does not isolate their individual effects. Closed-loop arrival order can change cache reuse. Each mode has 32 observations on a single laptop. Full prefills can interrupt ongoing streams, which is a plausible contributor to longer inter-token gaps. A controlled chunked-prefill experiment could test that explanation.
