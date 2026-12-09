# Short-request scheduling on a shared RTX PRO 6000

This experiment uses the same vLLM 0.34.0 and verified Qwen3.8-27B-FP8
checkpoint as the [first full-model baseline](qwen38-baseline.md). It
tests whether engine settings alone improve deadline attainment when
short requests and long prefills contend.

- FCFS serves as the fresh control.
- Equal priority and short first run on one priority-policy server.
  Equal sets all request priorities to 0. Short first sends -1 for
  short traffic and 0 for other traffic. vLLM selects the lower value
  first when it compares priority. [Engine arguments](https://docs.vllm.ai/en/stable/configuration/engine_args/)
- Per-request prefill cap uses the FCFS scheduler and a threshold of
  832 tokens. The global batch budget remains 8,192 tokens. This
  threshold matches the attention block size logged by the engine
  for this model, and applies when multiple requests compete.

## Protocol

All arms keep one 96 GB GPU, 32 sequences, max context 16,448, a GPU
memory target of 0.85 and prefix caching disabled. The client checks
usage and counts failed requests as deadline misses. Metrics start at
planned arrival, including client dispatch lag. P95 is nearest-rank
among completed requests and is read alongside offered/completed counts.
The priority server alternates equal and short-first order. FCFS,
priority and capped FCFS run in sequential processes, in that order.

For each policy, three trials test a fixed mixed burst, a 48-record
window of the pinned Mooncake tool trace, and dependent three-turn
jobs. Trace windows start at 1000, 1048 and 1096. Requests exceeding
the configured context are kept in the archive as ineligible before
dispatch. Dependent jobs reuse their scripted prompt histories.
Follow-up arrival times depend on when earlier turns finish.

## Results

| Metric | FCFS | Equal priority | Short first | FCFS, cap 832 |
|---|---:|---:|---:|---:|
| Mixed short first-text P95 | 13.71 s | 13.76 s | **3.53 s** | 4.31 s |
| Mixed short first text within 500 ms | 9/72 | 9/72 | 9/72 | 9/72 |
| Mixed short completion P95 | 15.01 s | 15.02 s | 14.83 s | 14.48 s |
| Mixed long completion P95 | 15.99 s | 16.02 s | 16.04 s | 15.99 s |
| Trace short first-text P95 | 19.61 s | 21.56 s | **2.11 s** | 18.93 s |
| Trace short completion P95 | 36.23 s | 36.46 s | 35.86 s | 35.80 s |
| Dependent jobs within 4 s | 0/24 | 0/24 | 0/24 | 0/24 |
| Dependent job completion P95 | 18.28 s | 18.30 s | 18.33 s | 18.32 s |

Short first cut the mixed first-text P95 by 74.3% against equal priority
on the same server. Per-trial P95 ranged from 3.50 to 3.53 seconds with
short first. All three mixed trials had exactly three short requests
within 500 ms in each arm. Completion tails were similar, including for
long requests. The cap helped first-text latency in the fixed mixed
burst but did little for the trace tail. It also raised the short
500 ms count in the dependent workload from 9/72 to 11/72.

The public windows include 144 arrivals per arm. The context rule excludes
13, leaving 10 short and 121 long requests. All eligible requests completed
in each workload and arm. A P95 with just 10 short trace requests is the
maximum in that sample. These bursts and scripted jobs do not establish
production tail percentiles or long-run fairness. The
[follow-up experiment](qwen38-budget.md) tests priority with a step-level
aggregate prefill limit.

[FCFS records](qwen38-priority-fcfs.json) ·
[Equal and short-first records](qwen38-priority-priority.json) ·
[Cap records](qwen38-prefill-cap.json)

## Reproduce

Use the [server command](qwen38-baseline.md#reproduce) with the same
weights and flags. Add --scheduling-policy priority for the equal and
short-first run. To measure capped FCFS, use --scheduling-policy fcfs
and --long-prefill-token-threshold 832. Use one server process at a
time. The --prefill-cap client flag labels an existing server setting.

```sh
python -m cachelab.priority_serving raw/toolagent.jsonl --policy fcfs --out local-fcfs.json
python -m cachelab.priority_serving raw/toolagent.jsonl --policy priority --out local-priority.json
python -m cachelab.priority_serving raw/toolagent.jsonl --policy fcfs --prefill-cap 832 --out local-cap.json
python -m cachelab.priority_report local-fcfs.json local-priority.json local-cap.json
```
