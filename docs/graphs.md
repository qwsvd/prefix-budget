# CUDA Graph replay for changing decode batches

A decode step repeats the same GPU operations with fresh token IDs, positions and KV page addresses. Recording those operations once per active batch size reduced worker time on a single RTX 3060 Laptop GPU. Prompt processing remains eager.

## Full HTTP service

Four clients submitted eight requests per trial to FP32 Qwen2.5-0.5B-Instruct. Both paths used packed projections, tiled attention, four paged slots and always-admit prefix caching. Each measured pair reset shared prefix state and alternated order. The graph path finished first in all eight warm pairs. All 128 measured sequences matched uncached greedy token IDs.

| Workload | Execution | Output tokens/s | Median first token (ms) | P95 completion (ms) |
|---|---|---:|---:|---:|
| [Short](graphs.json) | Eager | 90.05 | 93.7 | 567.4 |
| Short | Replay | 130.81 | 77.6 | 376.2 |
| [Mixed](graphs-long.json) | Eager | 61.20 | 151.8 | 774.1 |
| Mixed | Replay | 74.35 | 160.9 | 612.1 |

Warm throughput rose 45.3% on short prompts and 21.5% on mixed lengths. Mixed median first-token wait increased by 9.1 ms. Worker decode time per short burst averaged about 395 ms eager and 179 ms with replay. Scheduling, batch composition and cache hits can change as requests finish. These small synthetic trials do not establish production throughput.

## First use and memory

The first burst captured four graphs. Short requests took 759 ms together with capture versus 646 ms eager. Mixed requests took 1,198 versus 1,013 ms. These single observations are in the cold field and exclude model loading. The graph burst ran first in both cases, so other first-use costs can contribute. No additional captures occurred during measured pairs.

Each active batch size retains buffers and a graph memory pool. The benchmark keeps graphs resident across sequential schedulers using the same immutable weights, including during eager trials. Peak allocations in these files cannot isolate graph memory overhead. Replay is opt-in.

## Keeping changing addresses correct

The [decoder](../micro/batch.py) captures embedding through greedy selection on a side stream. The scheduler owns the page lifetime. Before replay it copies current IDs, positions and page addresses into stable buffers. The table has room for the full context. Each row reads only pages covered by its current position, even when the batch shrinks to shorter histories. Returning token IDs to the CPU completes the step before pages can be recycled.

The [GPU check](../micro/check_graphs.py) changes slot order and lengths from 1 to 1,024, poisons the next KV destination, and compares all newly written keys and values exactly against eager execution. It also compares token IDs. [Recorded run](graphs-check.json) covers 124 page reuses. CPU CI checks archived accounting. Repeating GPU correctness checks requires CUDA.

## Reproduce

Follow the [service setup](service.md). Adjust the library path for Windows. Add --batch-size 4 --paged --packed --tiled-attention --policy always --cuda-graphs to the server to enable the measured configuration.

```sh
python -m micro.check_graphs --weights .weights
python -m micro.pagebench --library build/libprefix_cache.so --graphs --out local-graphs.json
python -m micro.pagebench --library build/libprefix_cache.so --graphs --long --out local-graphs-long.json
```
