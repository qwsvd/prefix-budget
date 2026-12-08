# Chunked prefill under streaming load

[Short prompts](chunks.json) · [Mixed lengths](chunks-long.json) · [Scheduler](../micro/batch.py)

On a single RTX 3060 Laptop GPU, 256-token slices reduced the mixed workload's P95 inter-token gap by 39.8%. Output throughput fell 4.7% and P95 first-token wait rose 16.3%. Full prefill remains the default.

| Mix | Slice | Output tokens/s | First token P95 ms | Gap P95 ms | Completion P95 ms | Interleaved steps |
|---|---:|---:|---:|---:|---:|---:|
| Short | Full | 59.25 | 274 | 84.89 | 775 | 0 |
| Short | 64 | 37.54 | 779 | 85.12 | 1231 | 36 |
| Short | 128 | 51.35 | 433 | 82.64 | 916 | 12 |
| Short | 256 | 55.90 | 290 | 87.67 | 899 | 0 |
| Mixed | Full | 38.99 | 490 | 169.17 | 1132 | 0 |
| Mixed | 64 | 17.76 | 1547 | 95.41 | 1981 | 138 |
| Mixed | 128 | 26.85 | 1102 | 92.35 | 1360 | 71 |
| Mixed | 256 | 37.14 | 570 | 101.76 | 1211 | 26 |

The short 256-token condition never split a prompt. Its difference from full prefill illustrates timing variability. The mixed 128-token condition produced the smallest observed P95 gap, with a substantial first-token penalty.

## Reproduce

Follow the [native build and model setup](service.md). Substitute your shared library path on Windows.

```sh
python -m micro.compare --library build/libprefix_cache.so --sweep --out local-short.json
python -m micro.compare --library build/libprefix_cache.so --sweep --long --out local-long.json
python -m micro.serve --library build/libprefix_cache.so --batch-size 4 --prefill-chunk 256 --policy always
```

After prefix restoration, the worker processes one slice of the uncached suffix. Intermediate slices update KV state and skip the vocabulary projection. Between slices the worker advances existing streams by one batched token. Their separate slot storage leaves the partial prompt intact. Once those streams finish, the worker processes the remaining prompt together. Only the completed prompt publishes shared blocks.

Both sweeps use four loopback clients, four slots, Qwen2.5-0.5B FP32, always-admit and a 32-block shared cache. Each trial rotates the order of four settings. Each setting starts cold and receives eight prompts with 4–12 requested output tokens. The mixed workload extends every second prompt. All 256 measured responses matched the corresponding uncached greedy reference. Counts include repeated prompts.

Percentiles pool the client observations within each condition. Throughput divides total output tokens by summed trial duration. Closed-loop arrival order, batch occupancy, prefix reuse and laptop clock speeds can vary. Each condition has 32 requests. The results describe these workloads on this machine. Use a separate trace to validate a deployment choice.
