# Parallel value reduction in paged decode

On an RTX 3060 Laptop GPU the experimental path completed all four mixed-length HTTP trials faster than the fused baseline. The smallest paired difference was about 7 ms over eight requests. Keep the default until more hardware and traffic have been tested.

| Four concurrent clients | Fused | Parallel |
|---|---:|---:|
| Output tokens/s | 57.33 | 59.63 |
| Median first token (ms) | 178.7 | 162.6 |
| P95 completion (ms) | 966.9 | 777.0 |

Both modes use FP32 Qwen2.5-0.5B-Instruct and fused KV writes. Each receives an untimed warmup, then four trials of eight synthetic requests with alternating order and reset prefix metadata. All 64 timed outputs matched uncached greedy generation. Scheduling and cache hits can vary. With only 32 observations per mode, a few requests can shift P95 substantially. [HTTP samples](parallel-http.json)

## What changed

The [CUDA kernel](../micro/paged.cu) stages up to 64 page addresses in shared memory per query head. Head dimensions 64 and 128 have specialized code. Starting at 128 tokens, four warps scan interleaved positions and combine partial weighted sums. Shorter rows retain the serial value scan. Other head dimensions fall back to the original fused computation. The 1,024-token context limit stays unchanged.

Changing summation order can change rounding. Against dense PyTorch SDPA, maximum absolute error was 2.39e-6 or less across 13 lengths, two dimensions, two layers and recycled pages. The check poisons unused storage and verifies exact KV writes. [Numerical checks](parallel-check.json)

## Isolated timing

The table gives fused time divided by experimental time. Each cell uses median CUDA event time over 12 graph replays of 32 single-layer calls, with resident pages and head dimension 64. This measures the combined changes. At 16 tokens and batch four the experimental kernel was slightly slower. [All samples](parallel.json)

| Batch | 16 tokens | 128 | 512 | 1024 |
|---|---:|---:|---:|---:|
| 1 | 1.04× | 1.06× | 1.08× | 1.10× |
| 4 | 0.99× | 1.08× | 1.11× | 1.04× |
| 8 | 1.01× | 1.08× | 1.04× | 1.05× |

## Reproduce

Follow the [service setup](service.md). Adjust the native library and weights paths for your machine. Add --parallel-attention to a paged server to enable the experiment.

```sh
python -m micro.check_pages
python -m micro.kernelbench
python -m micro.pagebench --library build/libprefix_cache.so --weights .weights --parallel --long
```
