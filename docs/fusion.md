# Fused KV append and attention

[CUDA implementation](../micro/paged.cu) · [GPU timings](kernels.json) · [Short HTTP trials](fusion-short.json) · [Mixed HTTP trials](fusion-long.json) · [Numerical checks](fusion-check.json)

The earlier paged path copied each sequence's current key and value separately before launching attention. The fused path passes both tensors to the attention kernel. One thread block per KV group owns the write. Every query head reads the newest position directly from the input tensors. This removes a cross-block read-after-write hazard. Later decode steps see the stored values through ordering on the same CUDA stream.

The numerical check poisons the destination with NaNs before each append, checks exact stored K and V, and compares attention against dense PyTorch across 13 lengths, two head dimensions, two layers and recycled pages.

## Single-layer GPU timing

Ratios divide median separate time by median fused time. Higher than one favors fusion.

| Active sequences | 16 tokens | 128 | 512 | 1,024 |
|---:|---:|---:|---:|---:|
| 1 | 1.42× | 1.07× | 1.01× | 0.99× |
| 4 | 2.55× | 1.32× | 1.07× | 1.02× |
| 8 | 3.68× | 1.62× | 1.11× | 1.05× |

Each CUDA graph repeats the same layer operation 32 times with resident page tables, FP32 data, 14 query heads, two KV heads and dimension 64. CUDA events time 12 alternating graph replays per shape. Samples are divided by 32. Repeated access can favor warm caches. These timings exclude Python dispatch, projections, table construction and network activity.

## Four-client loopback service

| Workload | Separate tokens/s | Fused tokens/s | Separate P95 completion | Fused P95 completion |
|---|---:|---:|---:|---:|
| Short | 81.50 | 87.09 | 593.6 ms | 595.8 ms |
| Mixed lengths | 57.21 | 59.97 | 840.0 ms | 759.5 ms |

Both paths use the same paged storage, model and admission policy. Four alternating trials per workload and path use the [paging protocol](paging.md). Every output is checked against uncached greedy generation. The shorter first-token median on mixed prompts and the longer one on short prompts illustrate why throughput alone is insufficient. These are small, correlated laptop trials. The historical dense comparison used the v0.6.0 implementation. Check out that tag to reproduce it exactly.

## Run

Follow the [GPU and native library setup](service.md), then run these commands separately. Substitute the Windows DLL path when applicable.

```sh
python -m micro.check_pages
python -m micro.kernelbench
python -m micro.pagebench --library build/libprefix_cache.so --fusion --out local-short.json
python -m micro.pagebench --library build/libprefix_cache.so --fusion --long --out local-long.json
```

The server uses fusion when started with --paged. The comparison driver retains the separate-copy baseline. External serving-engine comparisons remain unmeasured.
