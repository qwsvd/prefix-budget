# Packing projections across prefill and decode

The [tiled kernel](tiled.md) accelerated one operation. To measure the rest of the request, the HTTP driver now records worker wall time for each prefill and each batch decode step. In the mixed-length grouped experiment, the control spent an average 634 ms per eight requests in prefill and 449 ms in decode. Both phases warrant attention.

## Two paired experiments

Each row has its own control. Read across rows only with care because clock speeds, scheduling and cache reuse can vary. Times are client median first-token milliseconds. Throughput counts generated tokens per second.

| Experiment and raw data | Control throughput | Candidate throughput | Control first token | Candidate first token |
|---|---:|---:|---:|---:|
| [Packed, mixed](packed-long.json) | 52.91 | 59.02 | 190.3 | 149.1 |
| [Packed, short](packed.json) | 82.81 | 86.17 | 94.7 | 96.7 |
| [Grouped, mixed](grouped-long.json) | 55.72 | 53.68 | 190.1 | 166.7 |
| [Grouped, short](grouped.json) | 81.86 | 77.84 | 93.6 | 96.4 |

Packing improved throughput by 11.5% on mixed lengths and 4.1% on short prompts. All four mixed pairs favored packing. Mean worker time per mixed burst fell from 656 to 613 ms for prefill and from 484 to 410 ms for decode. Short-prompt median first-token latency increased by 2 ms.

## Implementation

At startup, --packed concatenates Q, K and V weights and biases, and separately combines gate and up projections. Original names become views into the same storage. Each transformer layer uses two linear calls for these five projections during both prompt processing and generation. Packing temporarily allocates storage during startup. Both sides of the packed comparison use the same underlying weights, with the control calling each projection separately.

The independent --grouped-prefill experiment folds query heads into rows sharing one KV head. This removes explicit KV expansion but repeats the causal mask across query heads. It reduced throughput on both workloads. In serial mode it also applies to single-token calls. Both options remain off by default. Their combination has no HTTP benchmark here.

## Reproduce

Use the [service setup](service.md) and adjust paths for your platform. Repeat each command without --long for short prompts. To serve the measured packed configuration, add --batch-size 4 --paged --tiled-attention --policy always --packed.

```sh
python -m micro.pagebench --library build/libprefix_cache.so --packed --long --out local-packed-long.json
python -m micro.pagebench --library build/libprefix_cache.so --grouped --long --out local-grouped-long.json
```

One RTX 3060 Laptop GPU ran FP32 Qwen2.5-0.5B-Instruct. Four loopback clients sent eight synthetic requests per trial. Each comparison warmed both modes and alternated order across four measured pairs with reset prefix metadata and tiled decode. All 256 measured responses matched uncached greedy token IDs. Worker timings include Python and synchronization, exclude HTTP queueing, and do not isolate GPU kernels. Startup is excluded. These small repeated workloads cannot establish a production speedup or parity with other serving engines.
