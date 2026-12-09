# Aggregate prefill limit while short requests are present

[Native priority](qwen38-priority.md) improved first-visible-text latency
on Qwen3.8-27B-FP8, with little change to when short answers finished. This
experiment tests whether capping the total competing prompt work in each
step improves completion.

## Design

When a negative-priority request is waiting or running, the scheduler
allows at most 1,664 ordinary-priority prompt tokens per step across all
running and newly admitted requests. That is two of the 832-token cache
blocks reported for this checkpoint. The limit leaves the global 8,192-token
batch budget in place. Negative-priority work and ordinary-priority
decoding still use upstream budget checks. Without negative-priority
requests the extra limit does not apply.

The accounting charges the actual prompt tokens after upstream step
adjustments and refunds tokens for an in-step preemption. A request that
cannot take any of the remaining ordinary prefill budget is deferred.
The overlay uses the upstream async scheduler and keeps the same model
runner, priority ordering, GPU allocation and HTTP protocol. It checks
the exact installed scheduler source hash before constructing the
experimental method. It leaves the installed vLLM source unchanged.

The comparison launches two fresh processes using the same overlay,
one with the limit disabled and one with the limit at 1,664. Both send
exactly the same priority assignments and schedules for independent
requests. Dependent turns still wait for their previous responses. Each
arm measures three mixed bursts, three trace windows and three sets of
dependent jobs using the [priority study protocol](qwen38-priority.md).
The control runs first. The server logs aggregate budget usage periodically.

## Results

One RTX PRO 6000 (96 GB) served Qwen3.8-27B-FP8 under vLLM 0.34.0.
P95 uses nearest rank across pooled completed requests and measures from
planned arrival. All eligible requests and all dependent jobs completed
in both arms.

| Metric | Priority, limit off | Priority, limit 1,664 |
|---|---:|---:|
| Mixed short first-text P95 | 3.51 s | 0.91 s |
| Mixed short first text within 500 ms | 9/72 | 12/72 |
| Mixed short completion P95 | 14.82 s | 7.12 s |
| Mixed long completion P95 | 16.02 s | 16.48 s |
| Trace short first-text P95 | 2.40 s | 1.67 s |
| Trace short first text within 500 ms | 1/10 | 0/10 |
| Trace short completion P95 | 35.87 s | 35.39 s |
| Trace long completion P95 | 33.88 s | 35.56 s |
| Session short first-text P95 | 2.14 s | 0.85 s |
| Session short first text within 500 ms | 9/72 | 15/72 |
| Session short completion P95 | 4.84 s | 4.67 s |
| Dependent job completion P95 | 18.30 s | 18.33 s |
| Dependent jobs within 4 s | 0/24 | 0/24 |

The mixed burst saved 7.70 seconds at short-request completion P95
and added 0.46 seconds at long-request completion P95. On the public
trace, those changes were 0.48 seconds saved and 1.68 seconds added.
The short trace P95 is the maximum of 10 observations. The logged
cumulative maximum reached 1,664 ordinary prefill tokens through the
1,536th active step. The three sequential trials per arm measure one
device and one checkpoint. Production deadlines, steady-state throughput
and long-run fairness remain open measurements.

[Limit off records](qwen38-budget-0.json) ·
[Limit 1,664 records](qwen38-budget-1664.json) ·
[Scheduler counter samples](qwen38-budget-counters.json)

## Reproduce

Use vLLM 0.34.0 with the scheduler file SHA-256 listed in
[the overlay](../cachelab/vllm_budget.py), and make the repository root
importable with PYTHONPATH. The scheduler interface is version sensitive.
Run one server process at a time. Use the same value for the server
environment variable and the client report label.

```sh
PYTHONPATH="$PWD" PREFIX_ORDINARY_PREFILL_LIMIT=0 \
  vllm serve /path/to/qwen38-fp8 --host 127.0.0.1 --port 8765 \
    --served-model-name qwen38 --dtype bfloat16 --max-model-len 16448 \
    --max-num-seqs 32 --max-num-batched-tokens 8192 \
    --gpu-memory-utilization 0.85 --no-enable-prefix-caching \
    --scheduling-policy priority --async-scheduling \
    --scheduler-cls cachelab.vllm_budget.ReservedAsyncScheduler
python -m cachelab.priority_serving raw/toolagent.jsonl --policy priority \
  --ordinary-prefill-limit 0 --out local-budget-0.json
```

Repeat with 1664 in both commands and use local-budget-1664.json for the
second output. Keep the [FCFS archive](qwen38-priority-fcfs.json) in the
summary command to verify the original offered requests as well as the
two matched priority arms.

```sh
python -m cachelab.priority_report docs/qwen38-priority-fcfs.json \
  local-budget-0.json local-budget-1664.json
```

## Replay a separate trace interval

Use the same server commands above, starting with the limited arm.
Run the client once per server. Set LIMIT to 1664 for the first process
and 0 for the second. The first record index is zero-based. Three
consecutive windows of 48 records cover indices 2000 through 2143.
These windows are disjoint from the original 1000 through 1143 interval
of the same trace. The workloads replay timing and lengths with synthetic
token content.

```sh
python -m cachelab.priority_serving raw/toolagent.jsonl --policy priority \
  --ordinary-prefill-limit "$LIMIT" --trace-only-start 2000 --trials 3 \
  --out "qwen38-holdout-$LIMIT.json"
python -m cachelab.priority_report qwen38-holdout-0.json qwen38-holdout-1664.json
```

Run the report command after both clients finish. It checks the trace
digest, vocabulary, model label, expected trial indices, window starts,
request signatures and assigned priorities. The client label still relies
on the operator matching the server setting.

### Separate interval results

The limited server ran first, reversing the original order. Each arm
completed all 127 eligible requests. The context and length filters
excluded 17 of 144 records before dispatch.

| From planned arrival | Priority | Priority with limit |
|---|---:|---:|
| Short first-text P95 | 2.73 s | 1.14 s |
| Short first text within 500 ms | 1/14 | 1/14 |
| Short completion P95 | 42.34 s | 41.90 s |
| Long first-text P95 | 15.82 s | 17.24 s |
| Long completion P95 | 33.84 s | 33.97 s |

With 14 short requests, nearest-rank P95 selects the maximum for each
metric. Earlier first text again coincided with a much smaller change
in completion time. A useful next measurement is the distribution of
pauses during generation for each request. Subtracting pooled percentiles
would mix potentially different requests.

[Priority records](qwen38-holdout-0.json) ·
[Limited records](qwen38-holdout-1664.json)
