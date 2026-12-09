# Paged decode versus dense PyTorch SDPA

The experimental parallel kernel was faster than both dense paths in 9 of 12 shapes on one RTX 3060 Laptop GPU. At batch four and length 1,024 it took 271.14 microseconds versus 175.26 for grouped SDPA. A single baseline would hide how much the query layout matters.

[Raw timings and numerical errors](sdpa.json) · [Benchmark source](../micro/kernelbench.py)

## Median GPU time in microseconds

Lower is better. The ratio divides the faster dense median by the parallel median. Above one favors parallel. Fused is the default paged path.

| Batch | Tokens | Native GQA | Grouped SDPA | Fused | Parallel | Ratio |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 16 | 19.01 | 20.61 | 6.40 | 6.40 | 2.97× |
| 1 | 128 | 36.16 | 37.56 | 29.34 | 27.55 | 1.31× |
| 1 | 512 | 85.60 | 86.48 | 76.26 | 70.43 | 1.22× |
| 1 | 1024 | 165.25 | 165.98 | 150.98 | 138.02 | 1.20× |
| 4 | 16 | 20.45 | 15.03 | 4.80 | 4.77 | 3.15× |
| 4 | 128 | 40.32 | 27.17 | 21.41 | 19.78 | 1.37× |
| 4 | 512 | 139.42 | 88.16 | 79.23 | 71.90 | 1.23× |
| 4 | 1024 | 269.09 | 175.26 | 281.47 | 271.14 | 0.65× |
| 8 | 16 | 33.18 | 15.68 | 5.28 | 5.15 | 3.04× |
| 8 | 128 | 74.62 | 28.19 | 22.59 | 20.80 | 1.36× |
| 8 | 512 | 266.21 | 94.43 | 144.45 | 138.69 | 0.68× |
| 8 | 1024 | 521.92 | 179.87 | 287.81 | 273.89 | 0.66× |

## What each call does

Each path writes the latest key and value and computes one layer of decode attention. All share identical FP32 inputs, 14 query heads, two KV heads and head dimension 64. The dense paths start with contiguous resident histories and perform two slice copies. Native GQA calls PyTorch with enable_gqa=True. Grouped SDPA reshapes seven queries sharing each KV head into seven rows. Every row sees the same complete history, which is valid for single-position decode. This layout avoids explicitly repeating KV heads. PyTorch selects its backend automatically.

The paged paths start with resident 16-token pages and a prepared address table. Both fuse the append. Parallel also stages addresses and splits longer value scans. All five paths, including the separate-copy control in the JSON, passed comparison with grouped SDPA at absolute and relative tolerances of 2e-5.

## Reproduce and interpret

With the CUDA environment from the [service guide](service.md), run `python -m micro.kernelbench --out local-sdpa.json`. No downloaded weights are needed. The report records the device, PyTorch build, CUDA version and seed.

Each shape uses five warmup calls per path, then 15 timed graph replays with rotating order. Each replay repeats the same call 32 times on the same buffers. CUDA events exclude graph capture, allocation and host scheduling. Repeated data may stay in cache. Page preparation, changing lengths, model projections, network latency and conversion between layouts are outside the measurement.

The dense advantage at larger shapes motivates testing shared KV reads across query heads. Switching layouts at runtime would incur extra costs. The server default stays unchanged. These results do not establish full-model throughput or performance against vLLM or SGLang.
