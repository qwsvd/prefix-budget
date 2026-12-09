# Prefix Budget

**Which prompt prefixes deserve scarce KV memory?** Replay production-derived request traces, train a small admission model, and test when a simple rule wins.

[Interactive capacity planner](https://qwsvd.github.io/prefix-budget/) · [中文技术说明](docs/zh.md) · [Architecture and data](docs/design.md) · [Reproduce](#reproduce)

[![Reproduce](https://github.com/qwsvd/prefix-budget/actions/workflows/check.yml/badge.svg)](https://github.com/qwsvd/prefix-budget/actions/workflows/check.yml)

Large shared prompts can displace useful prefixes before they are reused. Prefix Budget lets a serving engineer compare three admission rules at the same capacity, inspect their sensitivity to delayed KV availability, and select a rule on earlier traffic before measuring it on later arrivals.

## Agent serving research

The [Qwen3.8-27B-FP8 baseline](docs/qwen38-baseline.md) found that 72 of 72 short requests met 500 ms on their own and 9 of 72 met it alongside long prefills on one RTX PRO 6000. The short-request P95 rose from 189 ms to 13.63 seconds. [Native short-request priority](docs/qwen38-priority.md) reduced mixed first-text P95 to 3.53 seconds with 9 of 72 still meeting 500 ms. [Research protocol and kernel checks](docs/agent-serving.md)

A [per-step cap on competing prefill](docs/qwen38-budget.md) cut short-request completion P95 from 14.82 to 7.12 seconds in a fixed mixed burst against matched native priority. Long-request P95 rose from 16.02 to 16.48 seconds. The public trace showed a smaller short-request gain and a larger long-request penalty.

## Startup cost of CUDA Graphs

Across nine isolated processes, prewarming cut the first eight-request burst from **948 to 579 ms** versus lazy capture. Preparation took another 496 ms. After traffic, both graph modes retained about 32.5 MiB more PyTorch allocations than eager decode. [Startup tradeoffs and raw runs](docs/startup.md)

## CUDA Graph replay with dynamic KV pages

On one RTX 3060 Laptop GPU, warm HTTP throughput increased from **90.05 to 130.81 tokens/s** on short prompts and **61.20 to 74.35** on mixed lengths. First use was slower, and mixed median first-token wait rose by 9.1 ms. Replay is optional. [Implementation, cold costs, correctness and raw trials](docs/graphs.md)

## Faster full requests with packed projections

Packing QKV and gate/up projections raised HTTP throughput by **11.5% on mixed lengths** and **4.1% on short prompts** in paired laptop trials. Short first-token latency rose by 2 ms. A separate grouped prefill experiment lost throughput on both workloads. [Worker timings, raw requests and reproduction](docs/projections.md)

## Tiled CUDA decode

The [new page-wise kernel](docs/tiled.md) beat both dense PyTorch SDPA layouts in all 12 tested shapes on one RTX 3060 Laptop GPU. At batch four and 1,024 tokens, single-layer time fell from 270.77 to 56.91 microseconds versus the previous parallel kernel. Mixed-length HTTP throughput changed by only +1.7%, with considerable trial variation. All 64 responses matched the reference.

## Where dense attention wins

In a [12-shape GPU comparison](docs/sdpa.md), experimental paged attention beat both dense PyTorch SDPA layouts in nine shapes. At batch four and 1,024 tokens, grouped dense attention won by a wide margin (175 versus 271 microseconds). The benchmark includes KV append and checks numerical agreement. These are single-layer timings.

## Choosing a queue timeout

[Compare three arrival rates](docs/queue-policy.md) across 576 measured requests. Set a first-token deadline and a rejection limit, choose on earlier bursts and check later outcomes. The offline selector runs with standard Python.

## Serving under overload

With 96 requests arriving on a fixed schedule, a 200 ms queue budget increased the number receiving a first token within 400 ms from **48 to 68**. It rejected 28 requests. At a 600 ms target, waiting won **78 to 68**. Queue expiry is optional and disabled by default. [All arrivals, latency targets and reproduction](docs/overload.md)

## Parallel paged attention

On mixed-length requests, an optional CUDA kernel raised throughput from **57.33 to 59.63 tokens/s** (+4.0%) on one RTX 3060 Laptop GPU. All 64 measured outputs matched uncached decoding. The kernel stages page addresses and splits longer value scans across four warps. One short shape regressed slightly, so the original path remains the default. [Design, timings and reproduction](docs/parallel.md)

## Independent Transformers comparison

All 128 HTTP responses matched the token IDs produced by Hugging Face Transformers 4.57.6. Four clients used the same FP32 Qwen weights, tokenizer and HTTP handler on one RTX 3060 Laptop GPU.

| Path | Output tokens/s | Median first token | P95 token gap |
|---|---:|---:|---:|
| Transformers serial | 33.61 | 677 ms | 29.6 ms |
| Prefix Budget serial | 36.15 | 637 ms | 26.8 ms |
| Paged continuous | 80.61 | 105 ms | 67.0 ms |
| Paged continuous with prefix reuse | 85.34 | 94 ms | 65.3 ms |

The serial comparison gives a 7.6% throughput difference. The larger gain includes continuous batching, and ongoing streams see longer gaps. The new external client accepts compatible vLLM and SGLang endpoints. Both external measurements remain pending. [Protocol and reproduction](docs/reference.md) · [Raw token IDs and timings](docs/reference.json)

## Fusing KV writes into decode attention

The paged CUDA path now appends the current key and value during attention. Across paired RTX 3060 HTTP trials, output throughput rose **6.9% on short prompts** and **4.8% on mixed lengths**. All 128 responses matched uncached generation. Short-prompt median first-token latency increased from 88.8 to 95.0 ms.

The isolated GPU effect depends strongly on shape. Eight sequences at length 16 ran 3.68× faster for one layer's append and attention operation. One sequence at length 1,024 measured 0.99×. [Kernel design, full sweep and reproduction](docs/fusion.md)

## Paged KV storage with a CUDA attention kernel

On an RTX 3060 Laptop GPU, the optional paged decoder used **19.875 MiB** of private decode KV versus **96 MiB** for four dense slots. Peak PyTorch allocation fell **3.75%** including model weights. Output throughput rose from **64.23 to 74.06 tokens/s** across four alternating HTTP trials. All 64 measured outputs matched uncached generation.

On mixed lengths, the throughput gain narrowed to **7.9%** and peak private decode storage reached 43.5 MiB. All 128 responses across both workloads matched uncached generation. The kernel reads 16-token pages through a device address table. [Implementation and limits](docs/paging.md) · [CUDA source](micro/paged.cu) · [Short prompts](docs/pages.json) · [Mixed lengths](docs/pages-long.json)

## How much should a new prompt interrupt an active stream?

On mixed-length prompts, 256-token prefill slices reduced the P95 gap between streamed tokens from **169.17 to 101.76 ms**. Throughput fell from 38.99 to 37.14 tokens/s and P95 first-token wait rose from 490 to 570 ms. Short prompts favored full prefill for throughput. All 256 measured responses matched uncached generation.

[Compare four slice sizes](docs/chunks.md) · [Interactive results](https://qwsvd.github.io/prefix-budget/#chunkStudy)

## Continuous batching on an RTX 3060 Laptop GPU

Four clients generated **58.40 tokens/s** with continuous decoding versus **28.14 tokens/s** with serialized execution. Median first-token latency fell from 823 to 116 ms. P95 gaps between tokens increased from 42 to 85 ms. All 64 measured responses matched the uncached reference token for token.

This paired experiment used eight synthetic prompts, four alternating trials and a shared admission policy. [Run it locally](docs/batching.md) · [Inspect the raw observations](docs/batch.json)

## Earlier serialized service experiment

[Run the service](docs/service.md) · [Per-request timings and generated tokens](docs/service.json)

The HTTP path connects the C++17 prefix index to physical Qwen KV tensors. Four loopback clients share one serialized GPU decoder. All 72 synthetic requests matched the corresponding uncached token sequence.

| Policy | Requests/s | Median queue wait | Median first token | P95 first token |
|---|---:|---:|---:|---:|
| Disabled | 4.47 | 617 ms | 662 ms | 794 ms |
| Always admit | 4.58 | 619 ms | 658 ms | 752 ms |
| Second touch | 4.37 | 642 ms | 698 ms | 806 ms |

Queueing dominated first-token latency in this short closed-loop run. Each policy has 24 observations. The small throughput differences warrant replication under a scheduler that can interleave requests.

## Native replay and request lifetimes

The [C++17 cache engine](docs/native.md) supports shared readers, explicit release on cancellation and admission rejection under memory pressure. Across 144 configurations, all 1,440,384 per-request hit counts matched Python. The median of the 144 replay speed ratios was **4.18×** on one Windows laptop. This measures cache bookkeeping only. The standalone tensor microbenchmark uses Python. The HTTP service uses the shared C++ library.

For the 2,048-block learned tool workload with immediate publication, native replay processed 1.90 million trace events/s with an instrumented P99 of 5.1 µs. Peak tracked cache metadata was 160.2 KiB. [Raw samples](docs/native.json) and the [planner](https://qwsvd.github.io/prefix-budget/) expose every configuration.

## Physical GPU check

On an RTX 3060 Laptop GPU, the simplest repeat-aware rule had the lowest median in both tests. All next-token argmax checks matched uncached Qwen2.5-0.5B. The largest absolute logit difference was below 0.000222.

| Sequential FP32 prefills | Disabled | Always | Second touch | Learned |
|---|---:|---:|---:|---:|
| 16 controlled sequences | 453.5 ms | 451.2 ms | **433.6 ms** | 439.1 ms |
| 128 compressed tool prefixes | 4592.7 ms | 4490.6 ms | **4466.9 ms** | 4480.4 ms |

The second workload preserves prefix equality using synthetic token IDs. Second touch and learned admission each reused 4,992 of 17,608 tokens. The median time difference between them was only 0.30%, with overlapping trial ranges. These four rotated trials give little reason to prefer the learned policy here. Timings include online scoring, copying and CUDA synchronization. [GPU protocol and reproduction](docs/gpu.md) · [Per-request timings](docs/gpu-tool.json)

## The result changes with the budget

Simulated reusable input tokens as a percentage of **all input tokens**, cold start, immediate publication. Higher is better. Each trace uses 512-token blocks. All policies use the same prefix-preserving leaf LRU eviction.

| Evaluation workload | Blocks | Always admit | Second touch | Learned gate |
|---|---:|---:|---:|---:|
| Conversation, final 2,407 requests | 2,048 | 5.28% | 9.98% | **10.20%** |
| Tool and agent, 23,608 requests | 64 | 28.94% | 32.86% | **33.62%** |
| Tool and agent | 2,048 | 36.04% | 39.24% | **40.10%** |
| Tool and agent | 8,192 | 46.31% | **46.51%** | 44.41% |
| Synthetic control, 3,993 requests | 2,048 | 15.48% | **16.16%** | 16.10% |

At 2,048 blocks on tool traffic, the learned gate gained about 4.06 percentage points over always admitting and 0.86 over second touch. At 8,192 blocks it lost to both. A fixed gate can discard useful prefixes when memory is plentiful. [All 144 replay configurations](docs/report.json) include 0 and 1,000 ms publication delays.

**Would we have picked the winner in advance?** A separate retrospective [chronological audit](docs/audit.json) selects a policy on the first 11,804 tool requests at 2,048 blocks and carries each policy's state forward. On the remaining 11,804 requests the selected learned gate reached 41.27%, versus 40.38% for second touch and 37.28% for always admit. The audit was designed after inspecting aggregate results. Independent traffic is still needed.

## Architecture

```mermaid
flowchart LR
  A[Timestamped block hashes] --> B[Parent-aware prefix IDs]
  B --> C[Arrival history]
  C --> D[Admission depth]
  B --> E[Longest cached prefix]
  D --> F[Delayed publication queue]
  F --> G[Bounded leaf LRU]
  G --> E
  E --> H[Token hits and capacity curves]
  I[Training-only future reuse labels] --> J[Logistic regression]
  J --> D
```

The seven-coefficient model estimates reuse within 128 arrivals. It trains from zero on 170,272 labeled block occurrences. Its coefficients, optimization loss and validation sweep are [public](docs/model.json). A transparent model makes leakage and policy failures easier to inspect. No foundation model is trained here.

## Does physical tensor reuse work?

A separate [Qwen2.5-0.5B CPU experiment](docs/micro.json) copies actual per-layer KV tensors and checks next-token logits against full recomputation. It uses 16 controlled token sequences, 32-token blocks, six resident blocks, four rotated trials and FP32 on a Ryzen 7 6800H with four threads.

| Policy | Reused tokens out of 1,552 | Median time for 16 prefills |
|---|---:|---:|
| Disabled | 0 | 6,089 ms |
| Always | 288 | 5,416 ms |
| Second touch | 576 | **4,448 ms** |
| Learned | 288 | 5,272 ms |

Every next-token argmax matched. Maximum absolute logit difference was below 0.000021. Timing includes tensor copies and model execution, with admission plans precomputed. These artificial inputs stress eviction and use a different block size from training. This check cannot establish production GPU latency, savings, or model quality.

## Reproduce

Python 3.11+ from the repository root. The core replay needs NumPy and no accelerator.

```sh
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m cachelab.bench
python -m cachelab.audit raw/toolagent.jsonl --out local-audit.json
python -m http.server 8000 --bind 127.0.0.1 --directory docs
```

Open [the local planner](http://127.0.0.1:8000). The benchmark downloads three pinned FAST'25 traces, checks SHA-256, retrains and writes the report. CI repeats the sweep and checks the report against the committed results.

For your own timestamp-ordered JSONL, use one shared, authorized cache namespace per file. Supply timestamp in integer milliseconds, input_length in tokens and hash_ids in 512-token units. Exclude raw prompts and separate incompatible model revisions, adapters and tenants. The tool assumes equivalent hashes are safe to reuse within a namespace.

```sh
python -m cachelab.bench --trace my.jsonl --blocks 128 512 2048 --delay 0 1000 --out local-report.json
python -m cachelab.audit my.jsonl --blocks 2048 --delay 1000
```

Load local-report.json in the planner. File processing stays in your browser. Audit uses the frozen public model and ten contiguous evaluation windows.

Optional physical check, about 1 GB of weights and several GB of RAM.

```sh
python -m pip install -r micro/requirements.txt
python -m micro.fetch
python -m micro.run
```

## Scope and provenance

The offline replay models prefix residency. The HTTP experiment adds physical GPU execution and loopback queueing. Production comparisons still require matched models, hardware, arrival schedules and latency targets across serving engines.

Data comes from the [Mooncake FAST'25 release](https://github.com/kvcache-ai/Mooncake/tree/a2d8a51ebe3bbbd1cf405439054830a8097e6182/FAST25-release). Please credit the upstream authors and observe their terms. The optional tensor path adapts [earlier Qwen inference code](https://github.com/qwsvd/yuxin-decode/tree/cca69da/draftscope) and uses [Qwen weights](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct). Code is MIT licensed. Upstream data and weights remain separately governed. Development used AI coding assistance.
