# Pay for CUDA Graph capture at startup or on first use?

A long-running replica can prepare graphs before accepting traffic. An on-demand process may care more about elapsed time from launch. The server now exposes both choices. The default remains eager decode.

Prewarming reduced first-burst time by 38.9% versus lazy capture once the service was ready. Including preparation, it took about 114 ms longer. Both graph modes retained about 32.5 MiB more allocated memory than eager after traffic.

| Mode | Setup ms | First burst ms | Setup + first ms | Second burst ms |
|---|---:|---:|---:|---:|
| Eager | <0.1 | 854 | 854 | 649 |
| Lazy capture | <0.1 | 948 | 948 | 456 |
| Prewarm | 496 | 579 | 1,062 | 460 |

| Extra allocated MiB | Ready | After second burst | Peak |
|---|---:|---:|---:|
| Eager | 0 | 39.6 | 56.9 |
| Lazy capture | 0 | 72.1 | 89.4 |
| Prewarm | 34.0 | 72.1 | 89.4 |

## What the timers include

Each cell is a median across three fresh processes per mode, with launch order rotated. Each process loads the same FP32 Qwen2.5-0.5B-Instruct weights on one RTX 3060 Laptop GPU. Four clients send eight short prompts twice with an eight-token output limit. Shared prefix state resets between bursts. The model, private page pool and any graphs stay resident. All 144 responses matched the corresponding token IDs from the first eager burst.

Setup starts after model loading, projection packing and paged scheduler construction. It measures the optional preparation step. Burst time covers all eight loopback responses. The combined column takes the median of per-process sums. It excludes common initialization, server thread launch and cache reset. The second burst is one repeat in each process. These timings cannot predict a production cold start.

## Memory scope

Each mode runs in its own process so eager measurements cannot inherit graph pools. Extra memory is PyTorch allocated bytes above the post-load baseline, converted to MiB. Ready includes synthetic pages and graph buffers. After traffic also includes live shared prefixes and reusable private pages. Peak covers preparation and both bursts. The JSON separately reports allocator reservations. Driver allocations, CUDA context memory and allocations outside PyTorch are outside these counters. The differences estimate the cost of enabling the feature in this configuration.

## How preparation works

Before the server listens, the decoder captures batch sizes one through the configured maximum. A synthetic token at position zero needs no historical KV. The fused kernel reads the current key and value directly. Temporary slots return to the private page pool even if capture fails. Synthetic traffic never enters shared prefix admission. Real requests supply their own positions, token IDs and page addresses on replay. See the [dynamic replay checks](graphs.md).

The cost grows with the number of batch sizes. Enable --prewarm-graphs together with --cuda-graphs only when startup time and memory permit. Omitting --prewarm-graphs captures each size on demand.

## Reproduce

[Raw process snapshots and responses](startup.json) · [GPU driver](../micro/startup.py) · [CPU summary](../cachelab/startup.py)

Use the [service setup](service.md) and adjust the native library path. The first command launches nine sequential processes. The second needs only standard Python.

```sh
python -m micro.startup --library build/libprefix_cache.so --weights .weights --out local-startup.json
python -m cachelab.startup docs/startup.json
python -m micro.serve --library build/libprefix_cache.so --batch-size 4 --paged --packed --tiled-attention --policy always --cuda-graphs --prewarm-graphs
```
