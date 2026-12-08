# Design and data contract

## What the replay knows

The [English upstream release](https://github.com/kvcache-ai/Mooncake/tree/a2d8a51ebe3bbbd1cf405439054830a8097e6182/FAST25-release) describes two one-hour online samples and a synthetic control. No prompt text is required. The pinned commit and byte digests live in [data.py](../cachelab/data.py).

| Stream | Requests | Use |
|---|---:|---|
| Conversation | 12,031 | First 7,218 train, next 2,406 validate, final 2,407 evaluate |
| Tool and agent | 23,608 | Transfer evaluation |
| Synthetic | 3,993 | Separate control |

Each split starts cold. The trace reader preserves file order for timestamp ties and rejects decreasing timestamps. Only complete blocks are eligible. The final partial block contributes to the denominator. Output length never enters training, admission or cache accounting. The simulator assumes all complete input blocks can be reused, including an exactly aligned final block. Engines requiring last-token recomputation may realize less benefit.

## Training and inference

For each occurrence, the label is one if the same parent-qualified prefix appears in the next 128 requests. The final 128 training requests provide future context only. There are 11,902 positives among 170,272 labeled occurrences. No evaluation request contributes a label to training.

Features are a bias, log prior count, log capped request gap, log depth, relative depth, log full-block length and log parent count. Count, gap and length transforms use log1p. Unseen gaps default to 4,096. History retains at most 65,536 recently touched prefix records, independent of the KV capacity. Its host memory is excluded from KV payload estimates. Interned IDs are offline bookkeeping and never numeric model inputs.

Damped Newton steps minimize mean binary cross entropy plus 0.001 times half the squared coefficient norm, including the bias. A validation sweep chooses the first threshold maximizing summed token hits at 512 and 2,048 blocks. The chosen 0.025 is an admission threshold. Probability calibration is untested. The model does not condition on cache size.

Always admits all complete blocks. Second touch stops at the first prefix with no retained history. Learned admission stops at the first score below threshold. Previously resident blocks remain reusable regardless of the current admission decision.

## Ordering and invariants

At each arrival, publish earlier requests whose fixed delay expired, look up the longest contiguous cached prefix, touch its ancestors, and enqueue the admission decision. Equal timestamps follow input order. With zero delay an earlier tied request is visible. With positive delay, history may know about an arrival before its KV becomes available. Pending allocations are outside the payload budget.

A block ID interns the pair of parent ID and remapped hash. Touching a path from deepest node to root ensures every ancestor is newer than its descendants. Evicting the oldest entry therefore removes a leaf. An independent test compares this ordering against explicit leaf scans across 6,000 randomized operations. A publication longer than capacity retains only its leading capacity-sized prefix. Evictions count removed resident entries, including final queue drainage.

Lookup and publication are linear in touched depth with amortized constant-time ordered-map updates. Resident payload is bounded after each publication. Temporary metadata, the offline request list, ID dictionary and pending queue can exceed this bound. The simulator stores IDs only. The optional microbenchmark stores real tensors in a separate pool plus an active sequence buffer.

## Interpretation

Token hit fraction equals 512 times total reusable blocks divided by all input tokens. The unlimited curve admits every complete block with the same delay. A larger hit fraction does not translate linearly into time saved. Attention cost, copying, decode traffic and queueing also matter.

For standard dense attention, payload bytes equal blocks × 512 × 2 × layers × KV heads × head dimension × bytes per element. Adjust for sharding and replication yourself. Latent attention, mixed layouts, sliding windows and quantization metadata need separate accounting.

The capacity planner reports the smallest **tested** budget meeting a target. Its winning policy is retrospective. The chronological audit selects by first-half token hits, breaks ties in listed policy order, and reports second-half regret against the best of the three simulated alternatives. Windows are descriptive and correlated. They are not independent trials.

## What would change the recommendation?

Test new time periods and tenant mixes. Compare against a serving engine's actual eviction policy. Include the cost of online feature extraction. Measure peak GPU memory, time to first token, inter-token gaps, tail latency and completed requests meeting service targets at fixed arrival rates. Record failures and cancellations. A deployment decision should use those measurements.
