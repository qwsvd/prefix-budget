# Processing one KV page at a time

The [previous comparison](sdpa.md) identified three losses at larger shapes. We used those results to design this experiment, so the same shapes are development measurements. On one RTX 3060 Laptop GPU the new kernel beat both dense PyTorch paths in all 12 cases. The full service showed a much smaller change.

## What changed

For 64-dimensional heads and at least 128 tokens, the [CUDA code](../micro/paged.cu) divides 128 threads into sixteen teams of eight. Each team scores one token and keeps its query slice in registers across pages. Each warp accumulates four value rows per complete historical page. A separate tail handles the partially filled page and reads the newest KV directly from the append inputs. Short rows and other head sizes retain existing algorithms.

## Single-layer append and attention

Median microseconds, lower is better. The ratio divides the faster dense time by tiled time. The previous parallel path remains available. At batch four and length 16 it was slightly faster than tiled.

| Batch | Tokens | Previous parallel | Tiled | Faster dense | Dense / tiled |
|---:|---:|---:|---:|---:|---:|
| 1 | 16 | 6.46 | 6.45 | 19.10 | 2.96× |
| 1 | 128 | 27.70 | 9.54 | 36.18 | 3.79× |
| 1 | 512 | 71.04 | 17.20 | 85.82 | 4.99× |
| 1 | 1024 | 139.49 | 30.88 | 166.35 | 5.39× |
| 4 | 16 | 4.90 | 5.08 | 15.34 | 3.02× |
| 4 | 128 | 20.19 | 7.70 | 27.44 | 3.57× |
| 4 | 512 | 72.42 | 19.94 | 88.72 | 4.45× |
| 4 | 1024 | 270.77 | 56.91 | 175.04 | 3.08× |
| 8 | 16 | 5.20 | 5.20 | 15.68 | 3.01× |
| 8 | 128 | 21.38 | 9.22 | 28.67 | 3.11× |
| 8 | 512 | 140.56 | 33.63 | 96.75 | 2.88× |
| 8 | 1024 | 278.46 | 62.24 | 184.93 | 2.97× |

The [raw sweep](tiled.json) uses the [SDPA protocol](sdpa.md) with six paths and 18 rotating timed replays per shape. CUDA graphs reuse resident FP32 buffers. The [ragged checks](tiled-check.json) cover page recycling, exact KV writes, both sides of the 128-token threshold and the 128-dimensional fallback. Maximum absolute error against dense attention was below 2.4e-6.

## Full service

Four clients used Qwen2.5-0.5B-Instruct on mixed lengths. After warmup, four alternating trials per path produced 64 responses matching uncached greedy tokens. Throughput moved from 55.57 to 56.49 tokens/s (+1.7%). Median first-token time increased from 170.1 to 174.1 ms. One paired trial accounts for most of the throughput difference. These [HTTP samples](tiled-http.json) provide limited evidence for a repeatable service gain. Prefill, projections, scheduling and streaming remain outside the kernel timing.

The server keeps the same default. Add --tiled-attention to a paged server to try this path. No vLLM or SGLang comparison was made.

## Reproduce

Follow the [service setup](service.md), adjusting library and weights paths as needed.

```sh
python -m micro.check_pages --tiled
python -m micro.kernelbench
python -m micro.pagebench --library build/libprefix_cache.so --weights .weights --tiled --long
```
