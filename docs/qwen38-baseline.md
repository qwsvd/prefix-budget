# Qwen3.8-27B-FP8 serving baseline on one Blackwell GPU

Stock vLLM 0.34.0 served the verified Qwen3.8-27B-FP8 checkpoint on one
RTX PRO 6000 Blackwell Server Edition. Driver 580.82.09 ran
PyTorch 2.14.0+cu130. The service completed every eligible request in the
three measured workloads. Heavy prompt arrivals still caused many
response deadlines to be missed.

## Short requests under competing prefill

Each arm has 72 short requests across three paired trials.
Each mixed trial adds eight 16,384-token prompts, so the mixed arm
also has 24 long requests. Each pair uses the same short prompt IDs
and planned arrival times. P95 values pool the 72 short requests
in each arm and include client dispatch lag.

| Workload | Short requests completed | Short first text within 500 ms | Short first-text P95 |
|---|---:|---:|---:|
| Short only | 72/72 | 72/72 | 189 ms |
| Short plus long | 72/72 | 9/72 | 13,628 ms |

Maximum dispatch lag was 3.41 ms in the mixed arm. Long completion P95
was 15,965 ms. In the paired short runs, 46 of 72 response text digests
matched. Token counts matched the requested limits. The remaining
digest differences were not diagnosed.

## Public trace and dependent turns

- The pinned [Mooncake trace window](toolagent-qwen38.json) offered
  48 requests. Three exceeded the configured context and were excluded
  before dispatch. All 45 eligible requests completed. The four short
  requests had a pooled first-text P95 of 20,320 ms and none met 500 ms.
  Four short observations are too few for a stable tail estimate.
- In the [dependent-turn workload](sessions-qwen38.json), 3 of 24 short
  requests met 500 ms. All eight three-turn jobs completed, with a
  completion P95 of 18,327 ms. None met the 4-second deadline.

These results characterize this workload and this engine configuration.
They do not compare quality across models or establish how other engines
behave. The short request alone arm is a traffic control. The long
prompt mixture intentionally puts a large prefill burst on the card.

## Reproduce

Use the checksum-verified FP8 snapshot described in
[the experiment plan](agent-serving.md). The vLLM startup log reported
28.42 GiB for model loading and 50.31 GiB available for KV cache.
Standard FlashAttention was selected for full attention. The startup
log also recorded a fallback from FlashInfer sampling. This baseline did
not change the engine's default scheduler.

```sh
vllm serve /path/to/qwen38-fp8 --host 127.0.0.1 --port 8765 \
  --served-model-name qwen38 --dtype bfloat16 --max-model-len 16448 \
  --max-num-seqs 32 --max-num-batched-tokens 8192 \
  --gpu-memory-utilization 0.85 --no-enable-prefix-caching
python -m cachelab.mixed_serving --long-tokens 16384 --pairs 3 --out local-mixed.json
python -m cachelab.trace_serving raw/toolagent.jsonl --start 1000 --count 48 \
  --context 16448 --out local-toolagent.json
python -m cachelab.session_serving --out local-sessions.json
```

[Mixed workload raw records](mixed-qwen38.json) ·
[Production trace raw records](toolagent-qwen38.json) ·
[Dependent job raw records](sessions-qwen38.json)

## Batch-token budget ablation

A separate server launch changed only --max-num-batched-tokens from 8192
to 1024. It reused the same model, arrival seeds, short prompt IDs, long
prompt IDs, context length and request limits. A short arithmetic
[smoke request](first-generation-qwen38.json) made before the second run
returned 42. The launches ran sequentially, so this is not a randomized
crossover across server configurations.

| Metric | Batch token budget 8192 | Batch token budget 1024 |
|---|---:|---:|
| Short-only first-text P95 | 189 ms | 125 ms |
| Mixed short first-text P95 | 13,628 ms | 14,719 ms |
| Mixed short first text within 500 ms | 9/72 | 9/72 |
| Mixed long completion P95 | 15,965 ms | 17,125 ms |
| Dependent jobs within 4 seconds | 0/8 | 0/8 |

Every eligible request completed again. The lower token budget alone did
not improve the deadline hit rate under the tested burst. This is
consistent with persistent competition between short arrivals and
ongoing long prefills, but the experiment does not identify a particular
queueing mechanism. A priority-policy comparison at the same token
budget can test whether preferential admission improves short deadlines
without unacceptable cost for long jobs.

[Mixed 1024 raw records](mixed-qwen38-1024.json) ·
[Trace 1024 raw records](toolagent-qwen38-1024.json) ·
[Dependent jobs 1024 raw records](sessions-qwen38-1024.json)
