# Paged decode attention

[CUDA source](../micro/paged.cu) · [Page pool](../micro/pages.py) · [HTTP measurements](pages.json) · [Numerical checks](page-check.json)

The optional backend allocates private decode KV in 16-token pages. Each page holds all layers, both K and V, all KV heads and their head dimensions. A request grows its page list as it advances. Completion and detected cancellation return pages to the worker's free list. The pool retains its high-water allocation until the scheduler is destroyed. Shared prompt residency still uses the C++ index and the prefill scratch buffer remains dense.

For each decode step the worker uploads a table of device addresses in logical sequence order. Each CUDA block handles one query head of one sequence. Four warps compute scaled dot products directly from the pages. A shared-memory maximum and sum implement stable softmax. Threads then accumulate the weighted values. Grouped query heads address their corresponding KV head directly. Position bounds exclude stale page tails. The worker owns the pool on a single CUDA stream.

The implementation targets FP32, head dimensions up to 128 and contexts up to 1,024 tokens. It builds the bundled kernel at runtime through NVRTC. The measured environment was Windows, CUDA 13.0 PyTorch and an RTX 3060 Laptop GPU. Linux CUDA execution remains unverified.

## Reproduce

The [mixed-length run](pages-long.json) extends every second prompt. Add `--long` to the pagebench command. On this workload, dense and paged throughput were 53.51 and 57.72 tokens/s. Peak private decode storage fell from 96 to 43.5 MiB. Across the four trials, peak PyTorch allocation fell from 2078.06 to 2025.57 MiB. P95 completion fell from 962 to 789 ms. All 64 additional responses matched the reference. The table below covers the original short workload.

Follow the [native library and model setup](service.md). Substitute the compiled DLL path on Windows.

```sh
python -m micro.check_pages
python -m micro.pagebench --library build/libprefix_cache.so
python -m micro.serve --library build/libprefix_cache.so --batch-size 4 --policy always --paged
```

Omitting --paged selects dense storage. The page benchmark alternates dense and paged order over four trials. Each trial starts a fresh scheduler and resets the shared cache. Four closed-loop clients submit eight synthetic prompts with generation budgets from 4 to 12. Both modes use full prefill, always-admit, 32 shared blocks and the same FP32 model. All 64 measured responses matched the uncached greedy reference.

| Metric | Dense | Paged |
|---|---:|---:|
| Private decode KV high water | 96 MiB | 19.875 MiB |
| Peak PyTorch allocation | 2040.70 MiB | 1964.20 MiB |
| Output tokens/s | 64.23 | 74.06 |
| Median first token | 109.22 ms | 96.16 ms |
| P95 completion | 796.48 ms | 609.92 ms |

The dense baseline reserves four full 1,024-token slots. Paged runs allocated 53 pages and served 53 additional page assignments from the free list per trial. Savings depend on occupancy. At full context the payload advantage can disappear. Peak allocation includes weights, scratch buffers and active tensors tracked by PyTorch. CUDA driver memory and allocator reserves are excluded.

Throughput uses completed output tokens divided by pooled trial time. The timed HTTP loop includes page-table construction and tensor writes. Model loading, scheduler construction and runtime compilation occur outside that loop. Both storage and attention implementation change together. These short, correlated trials measure the combined effect on one machine.

The independent numerical check covers 13 lengths from 1 to 1,024, two head dimensions, two layers and two page assignment orders. It fills unused entries with NaNs to expose tail reads. The largest absolute deviation from dense PyTorch attention was 2.03 × 10⁻⁶. CI checks archived measurements. Running the kernel requires local CUDA hardware.
