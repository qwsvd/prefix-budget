# Agent serving under a fixed GPU budget

**Research question.** Can a serving policy complete more multi-turn jobs before their deadlines when short interactive requests share the same GPU? We will require comparable short-request tail latency and count failures against the policy.

Multi-turn jobs leave cached state while they wait for a tool or the next turn. Retaining that state can prevent expensive recomputation. It can also crowd out other requests. [Kimi's Mooncake paper](https://www.usenix.org/system/files/fast25-qin.pdf) grounds the cost of recomputation and the importance of latency objectives. [Penelope](https://arxiv.org/abs/2611.00391) already studies agent-aware eviction and suffix reuse. This proposal makes no novelty claim about session-aware eviction.

## Experiment design

1. Replay [Mooncake's released traces](https://github.com/kvcache-ai/Mooncake/tree/main/FAST25-release) at their recorded arrival times, with bursts and steady periods. Check the schema before treating any rows as a single job. Use a separate, deterministic multi-turn harness with explicit session IDs, dependency order, tool wait times and deadlines where the trace cannot support session-level measurement. Publish the generator, seeds and data provenance. No private logs are needed.
2. Pin the model revision, precision, generation controls and engine versions. Use the same arrivals, input IDs, output limits and memory budget across arms. Freeze target latencies and the policy on development traffic before evaluating held-out sessions and burst patterns. Publish all trials, including regressions.
3. Compare stock vLLM and stock SGLang. Measure an engine against itself with default caching, built-in cache-aware admission where available, and a simple age-based admission rule before enabling an experimental policy. Choose the strongest feasible baseline on development traffic. Where a baseline is unavailable on the provider's driver, report it as missing.
4. Start with an admission policy that uses observed session activity, queued work and estimated prefill cost. Give priority to jobs that can still finish within their deadline, accounting for short-request latency. Measure admission and scheduling overhead. Evaluate the simplest policy that survives holdout validation before modifying an upstream cache implementation.
5. Count completed multi-turn jobs within deadline per GPU-hour at fixed load as the primary outcome. Report short-request P95 first-visible-text latency, long-job completion latency, rejected and incomplete work, output checks, prefill tokens recomputed when observable, and peak memory. Report uncertainty across independent arrivals. A gain obtained by rejecting more work must pass the same rejection guardrail.
6. Before proposing an upstream patch, require a repeatable gain over the strongest baseline in held-out traffic with the latency and rejection guardrails met. An unreproduced result stays an experiment. Preserve all negative results and reconsider the hypothesis.

## Initial hardware and model

The remote RTX PRO 6000 Blackwell has approximately 96 GiB of VRAM and a 50 GiB data volume. Initial target is [Qwen3.8-27B-FP8](https://huggingface.co/Qwen/Qwen3.8-27B-FP8), an official FP8 model from Alibaba. The ModelScope listing on the remote instance reported 30,866,866,928 bytes for the weight shards. The [BF16 repository](https://huggingface.co/Qwen/Qwen3.8-27B/tree/main) lists 55.6 GB and would leave inadequate space on that volume for weights and dependencies. Use a single verified model snapshot for both engines. Keep package and model caches on the data volume.

On 2026-12-09, the [latest vLLM release](https://github.com/vllm-project/vllm/releases/tag/v0.35.0) used CUDA 13.2.1 for its default build. This host advertises driver 580.82.09 and CUDA 13.0. Verify a supported build with an actual model load and token generation before any timed evaluation. The first baseline candidate is [vLLM 0.34.0](https://github.com/vllm-project/vllm/releases/tag/v0.34.0), which publishes a CUDA 13.0 build and offers opt-in cache-aware admission. Include that built-in policy in the comparisons. Support for Qwen3.8 must also be checked against the pinned SGLang build. [The first vLLM baseline](qwen38-baseline.md) measures both synthetic and production-derived request traffic. SGLang remains pending.

## First measurement

[Raw capacity run](kv-capacity.json) · [Reproduction code](../micro/kv_capacity.py)

On the remote GPU we allocated and zero-filled all 28 layers of a **synthetic** BF16 cache using Qwen2.5-7B geometry. The largest shape used exactly 56 GiB for 32 sequences with 32,768 cached positions each. This establishes an observed storage scale. It does not measure the cache layout or capacity of Qwen3.8, whose architecture differs.

For one layer, the driver populates random keys and values, checks one full-history output against an explicit FP32 calculation, and times warmed grouped PyTorch SDPA. The largest shape took a median 1.417 ms per call. Model projections, queueing, text generation, other transformer layers and end-to-end correctness are outside this measurement. Large cases require sufficient free VRAM. A case that cannot leave 1 GiB for workspace is marked skipped.

```sh
python -m micro.kv_capacity --out local-kv-capacity.json
```

## First service smoke test

The [mixed-burst client](../cachelab/mixed_serving.py) uses vLLM's tokenizer endpoint
and streams token-ID completions. It pairs 24 short requests with an identical
short arrival schedule plus eight long requests. The long requests join
partway through the burst. Each pair shares the same short prompt IDs. The
client measures first **visible text**, not internal first-token timing.
It checks input and output usage and retains failed requests in the offered
count. Synthetic prompts and closed sets of short bursts are a smoke test for
interference before a trace-backed experiment.

After verifying compatibility between the installed engine and the FP8
checkpoint, run both commands on the GPU host. Use the same tokenizer and
maximum context for follow-up variants. The initial smoke test disables
prefix caching to isolate competition from prompt prefill.

```sh
vllm serve /path/to/qwen38-fp8 --host 127.0.0.1 --port 8765 \
  --served-model-name qwen38 --dtype bfloat16 --max-model-len 16448 \
  --max-num-seqs 32 --max-num-batched-tokens 8192 \
  --gpu-memory-utilization 0.85 --no-enable-prefix-caching
python -m cachelab.mixed_serving --model qwen38 --out local-mixed-serving.json
```

## Replaying published arrival times

[Trace replay](../cachelab/trace_serving.py) accepts a contiguous window of the
pinned Mooncake files. It maps each parent-qualified 512-token prefix block
to synthetic token IDs. Requests sharing a complete upstream prefix get the
same IDs there. Partial tails use a per-request synthetic seed. Original text,
session boundaries and model answers are unavailable. The test preserves
input and requested output lengths and arrival offsets at 1×. Cases exceeding
the server context are reported separately without truncation. A published
result should report dispatch lag and failed requests alongside the latency
of completed requests.

```sh
python -m cachelab.data
python -m cachelab.trace_serving raw/toolagent.jsonl --start 1000 --count 48 \
  --context 16448 --out local-toolagent.json
```

The pinned tool trace window above contains 45 eligible and three ineligible
requests. Eligible requests total 254,950 input tokens and 3,360 requested
output tokens and arrive over six seconds. These are workload properties
verified offline. They are not inference performance measurements.

## FP8 execution check on Blackwell

The [projection probe](../micro/fp8_projection.py) ran on the RTX PRO 6000
using PyTorch 2.8.0 and CUDA 12.8. The matrix has 5,120 input columns and
17,408 output columns, following the dimensions listed in the
[Qwen3.8-27B-FP8 model card](https://huggingface.co/Qwen/Qwen3.8-27B-FP8).
Inputs and weights are synthetic, rounded to E4M3 before both paths.
FP8 and BF16 both return BF16 outputs. All shapes pass the configured
numerical comparison.

| Input rows | FP8 median µs | BF16 median µs |
|---:|---:|---:|
| 1 | 23.53 | 123.47 |
| 32 | 33.20 | 154.51 |
| 256 | 114.14 | 189.63 |

[Raw CUDA event samples](fp8-projection.json). Eight warmup calls per mode
precede twelve alternating trials of sixteen calls each. The weights and
inputs are already resident and quantized. Preparation, dynamic scaling,
blockwise checkpoint quantization, model correctness and HTTP throughput
are outside the measurement. This is an execution check on one projection
shape. It does not measure the production quantization path.

```sh
python -m micro.fp8_projection --out local-fp8.json
```

The client reports first-visible-text time measured both from dispatch and
from the planned arrival. The deadline counter uses planned arrival, so
slow client dispatch consumes the response budget and failures count as
misses. Set --deadline-ms to the same value in both arms. Latency quantiles
are conditional on completion, so read them together with offered,
completed and deadline-hit counts.

## Checkpoint-scale FP8 correctness

The [block-scaled projection](../micro/fp8_block.py) reads the gate weight
and its 128 by 128 scale grid from layer 56 of the actual
[Qwen3.8-27B-FP8 snapshot](https://huggingface.co/Qwen/Qwen3.8-27B-FP8/tree/c3a462cc3d38cf351f3b26cbd763469eeb74ef81).
On Blackwell, a Triton kernel computes FP8 partial products in 128-column
slices, applies each activation and checkpoint weight scale, and accumulates
in FP32. The reference dequantizes the **same** operands and multiplies
them in FP32 with TF32 disabled. The weights are real. Activations are
synthetic and quantized identically for both paths.

The maximum absolute difference across 1, 17 and 64 activation rows
was 2.87e-6 or less. The 17-row case also exercises the partially filled
output tile. This is a local numerical check of one weight and kernel.
It does not assess output quality, vLLM compatibility or performance.

[Numeric results](fp8-block.json). Verify that layers-56.safetensors has
SHA-256 eb0a8139a36138639a37219c158b9415412b68d316235061a72e57da5509c188.

```sh
python -m micro.fp8_block /path/to/layers-56.safetensors
```

## Fused gate and up projections

Using the same verified Qwen3.8 shard, the [Triton implementation](../micro/fp8_swiglu.py)
computes gate and up projections with shared activation reads, applies SiLU,
and multiplies the result before writing to global memory. The comparison calls
the existing block-scaled Triton projection twice and uses PyTorch for SiLU and
the elementwise multiply. Both use the same resident weights and prequantized
synthetic activations. Maximum output difference was below 1e-6.

| Input rows | Separate eager | Fused eager | Separate graph | Fused graph |
|---:|---:|---:|---:|---:|
| 1 | 164.61 µs | 129.94 µs | 155.56 µs | 126.81 µs |
| 17 | 184.08 µs | 136.85 µs | 177.28 µs | 134.18 µs |
| 64 | 187.00 µs | 139.99 µs | 180.63 µs | 137.14 µs |

Each [timing series](fp8-swiglu.json) reports twelve alternating CUDA event
samples, with sixteen calls per sample and five warmup calls. Graph replay
reduces manual dispatch overhead. Quantization, down projection, differences
from production engine kernels, and service throughput are outside this
comparison.

```sh
python -m micro.fp8_swiglu /path/to/layers-56.safetensors
```

## Dependent tool turns

The [session replay](../cachelab/session_serving.py) schedules 24 short
requests and eight synthetic three-turn jobs. In each job, the next turn
is scheduled only after the prior response completes and a fixed mock
tool wait elapses. A failed turn ends the job and counts as a deadline
miss. The two cohorts have separate deadlines. The whole-job timer starts
at its planned arrival and ends after the final response.

Each turn adds scripted tokens to the previous prompt, so the requests
are exactly reproducible across engines and can share a cache prefix.
Later prompts do not include the actual generated answer. The workload
models per-turn timing and retention of history. It does not evaluate
agent task quality or reproduce session relationships in the public
Mooncake trace. The command emits the overall counters and per-turn
records. [The first measured run](qwen38-baseline.md#public-trace-and-dependent-turns) records all eight job outcomes.

```sh
python -m cachelab.session_serving --model qwen38 --short-deadline-ms 500 \
  --job-deadline-ms 4000 --out local-session-serving.json
```
