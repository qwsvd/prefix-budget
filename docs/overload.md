# When should a busy decoder stop accepting work?

A support chatbot might need a first token within 400 ms. A background task might tolerate 800 ms. The same GPU trace favors different queue policies for those two targets.

## Count every arrival

Each column covers 96 offered requests. A rejection always misses the target. A success must complete with the expected token IDs and deliver its first token by the stated time. The first-token clock starts at client dispatch.

| First-token target | Wait for a slot | Expire after 200 ms in queue |
|---|---:|---:|
| 200 ms | 26 | 29 |
| 300 ms | 38 | 68 |
| 400 ms | 48 | 68 |
| 500 ms | 64 | 68 |
| 600 ms | 78 | 68 |
| 800 ms | 96 | 68 |
| Completed | 96 | 68 |
| Rejected | 0 | 28 |

The 400 ms success rate rose from 50.0% to 70.8%. At 600 ms waiting won. Among completed requests, first-token P95 fell from 704 to 236 ms. That comparison excludes 28 rejections, whose P95 response time was 228 ms. A retry adds load and delay. This experiment sent no retries.

## Request lifecycle

Add `--queue-ms 200` to a batched [server](service.md). Zero keeps the existing wait policy. The 16-handler limit still applies independently. A request starts its budget after tokenization when it enters the scheduler. A condition variable protects FIFO removal and slot admission. Either the caller removes expired work while the GPU is busy or the worker checks the clock before granting a slot. Once admitted, generation may finish beyond the budget. This setting cannot guarantee a first-token deadline.

HTTP success headers now wait for the first stream event. Queue expiry returns HTTP 503 with JSON error `queue_timeout` and a one-second Retry-After hint. The existing handler saturation response is distinct. Clients should cap retries and add jitter.

## Reproduce

[Raw requests and reference IDs](overload.json) · [Driver](../micro/overload.py) · [Scheduler](../micro/batch.py)

After the native and model setup in the service guide, run the following command with your library path.

```sh
python -m micro.overload --library build/libprefix_cache.so --weights .weights
```

One RTX 3060 Laptop GPU served FP32 Qwen2.5-0.5B-Instruct with four paged slots and always-admit prefix caching. Each burst schedules 24 loopback requests 45 ms apart regardless of response time. Eight synthetic prompts repeat three times with an eight-token output cap. Each policy gets one warmup burst and four measured bursts in alternating order. Shared cache state resets between bursts. Maximum measured launch lag was below 1 ms. All 164 completions matched uncached greedy output.

These short, correlated bursts illustrate a tradeoff. Production decisions also need sustained traffic, realistic retries, per-tenant fairness and the cost of dropping requests. Keep expiry disabled when every request must finish.
