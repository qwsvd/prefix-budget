# Independent decoder comparison

[All input IDs, reference outputs and request timings](reference.json) · [Local driver](../micro/reference.py) · [External client](../cachelab/external.py)

## Local protocol

The same loopback HTTP handler, tokenizer, pinned Qwen2.5-0.5B-Instruct weights, FP32 precision and greedy stopping rules serve four paths on one RTX 3060 Laptop GPU. Both model implementations remain resident. Four clients submit eight synthetic raw prompts per trial with budgets of 4–12 tokens. Four trials rotate path order. Each measured run starts with cold shared prefix metadata. Model loading and warmup precede measurement.

The reference runs Hugging Face Transformers 4.57.6 with SDPA and per-request past_key_values under a serial lock. Prefix Budget serial uses the same locking pattern. Paged modes use four continuous decode slots and fused CUDA attention. Only the final mode admits shared prefixes, with 32 blocks of 16 tokens each. All 128 measured sequences matched the independent reference token for token.

| Path | Output tokens/s | Median first token (ms) | P95 gap (ms) | P95 completion (ms) |
|---|---:|---:|---:|---:|
| Transformers serial | 33.61 | 677.1 | 29.6 | 1055.4 |
| Prefix Budget serial | 36.15 | 636.9 | 26.8 | 930.6 |
| Paged continuous | 80.61 | 105.4 | 67.0 | 639.7 |
| Paged continuous with reuse | 85.34 | 93.9 | 65.3 | 607.3 |

The two serial paths differ by 7.6% in throughput. Enabling shared reuse on the paged path adds 5.9% in this sample. The full 2.54× ratio combines implementation, scheduling, streaming and cache changes. Gaps between successive tokens increased under batching. Closed-loop arrivals and cache opportunities vary with response time. These 32 observations per path come from repeated prompts on one laptop.

Follow the [native build instructions](service.md) and use a CUDA environment with space for both FP32 models. Substitute your DLL path on Windows.

```sh
python -m pip install "transformers==4.57.6"
python -m micro.reference --library build/libprefix_cache.so --out local-reference.json
```

## External servers

The external client targets the completions protocols documented by [vLLM](https://docs.vllm.ai/en/latest/serving/openai_compatible_server/) and [SGLang](https://docs.sglang.io/docs/basic_usage/openai_api_completions). Both external runs remain pending. Only the stream parser and local reference have been tested here.

Use the revision recorded in reference.json on the same GPU, one server at a time. Match FP32, greedy decoding, context limit and cache policy. Record the exact command, version and hardware. Disable automatic prompt decoration. For a first comparison disable prefix reuse and compare to the local paged path without reuse. The external client warms up with the same prompts and cannot reset a remote cache. Enabled-cache measurements therefore require separate interpretation.

```sh
python -m cachelab.external --url http://127.0.0.1:8000/v1/completions --model Qwen/Qwen2.5-0.5B-Instruct --engine "ENGINE AND VERSION" --hardware "GPU AND DRIVER" --settings "REVISION AND LAUNCH FLAGS" --out local-external.json
```

The endpoint must accept token-ID prompts and streaming usage. Set PREFIX_API_KEY only if your endpoint requires authentication. The client compares decoded text and both usage counts. A mismatch suppresses throughput and exits with an error after writing the report. Providers can count EOS differently. Text equality is weaker than token-ID equality. First visible text can arrive after several tokens, so keep that timing distinct from the local first-token metric. Inspect all mismatches and record failed runs.
