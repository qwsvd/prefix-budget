# Choosing a queue timeout under a rejection limit

How many callers receive a first token within 400 ms if the service may reject at most 10%? Change either constraint and rerun the decision locally with standard Python.

```sh
python -m cachelab.queue_policy docs/load-95.json docs/load-65.json docs/overload.json --target-ms 400 --max-reject-pct 10
```

For each arrival interval, the [selector](../cachelab/queue_policy.py) uses the first two bursts per policy. It removes candidates above the rejection limit, maximizes timely responses, then breaks ties by fewer rejections and smaller numeric setting (zero disables expiry). If none qualify it returns null. The last two bursts score both options and flag whether the selected one still meets the cap. Every rejection counts as a deadline miss.

## Results on the last two bursts

Each cell shows timely responses and rejections out of 48 arrivals. All completed responses were checked against uncached greedy token IDs.

| Spacing | Wait (timely / rejected) | Expire (timely / rejected) | Selected at 10% |
|---|---:|---:|---|
| [95 ms](load-95.json) | 48 / 0 | 48 / 0 | 0 ms |
| [65 ms](load-65.json) | 48 / 0 | 43 / 5 | 0 ms |
| [45 ms](overload.json) | 24 / 0 | 35 / 13 | 0 ms |

At 45 ms spacing, the 200 ms timeout rejected 15 of 48 earlier requests. A 10% limit therefore selects waiting. Allowing 35% selects expiry, which delivers 11 more timely responses on later bursts but rejects 13 people. These limits illustrate a choice and do not prescribe a service objective.

## Scope and reproduction

The three files contain 576 measured arrivals in total. The 45 ms file comes from the earlier [overload experiment](overload.md). The other two use the same RTX 3060 Laptop GPU, four paged slots, eight repeated synthetic prompts, alternating order and one warmup per policy. Rates were measured separately. Each burst starts with reset prefix metadata. No retries were sent.

This is an offline comparison. The server keeps its existing default. The split checks later repetitions of the same prompts, with no guarantee for unseen traffic. The earlier 45 ms results were already public when we designed this analysis.

Follow the [service setup](service.md) and run once per interval, replacing 95 with 65 or 45 and choosing a distinct output file.

```sh
python -m micro.overload --library build/libprefix_cache.so --weights .weights --interval-ms 95 --out local-95.json
```
