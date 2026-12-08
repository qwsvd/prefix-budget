# Streaming inference with a native prefix index

[Raw client timings and generated IDs](service.json) · [HTTP server](../micro/serve.py) · [Load generator](../micro/load.py)

The loopback server runs Qwen2.5-0.5B in FP32. Each HTTP handler tokenizes a raw prompt. A lock grants one handler exclusive access to the decoder and cache. Up to 16 handlers can be admitted, including the active handler. Excess requests receive HTTP 503. Lock acquisition order depends on the operating system.

The C++ index selects the longest resident prefix and pins it during restoration. Python owns the CUDA tensors, checks the exact token prefix before reuse, copies matching blocks into the active sequence and evaluates the suffix. Reading the next token ID synchronizes the forward pass before releasing the pin. Publication returns a snapshot of resident IDs. Python drops evicted tensors and clones newly admitted blocks. Snapshot transfer and reconciliation scale with resident block count.

Each key hashes the complete token prefix using the first 64 bits of SHA-256. Only complete 16-token blocks before the last input position are eligible. The single process assumes one trusted cache namespace, fixed weights and one tokenizer. Restart to clear all state. A stream ending without the final done event indicates an incomplete response. Socket writes happen under the decoder lock, so slow readers can delay other requests.

## Build and run

Use Python 3.11+, a C++17 compiler and CMake. Install CUDA-enabled PyTorch for GPU runs. Pass --device cpu for a CPU run. From the repository root run the following commands.

```sh
python -m pip install -r requirements.txt -r micro/requirements.txt
python -m micro.fetch
cmake -S native -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release
python -m micro.load --library build/libprefix_cache.so --out local-service.json
python -m micro.serve --library build/libprefix_cache.so --policy second
```

For a Visual Studio multi-configuration build use build/Release/prefix_cache.dll. The load generator starts its own ephemeral loopback server. The last command launches an interactive server on port 8765.

```sh
curl -N -H "Content-Type: application/json" -d '{"prompt":"The capital of France is","max_tokens":6}' http://127.0.0.1:8765/generate
```

Responses are newline-delimited JSON with token IDs. Decode the accumulated IDs with the pinned tokenizer. The server accepts up to 128 generated tokens within a combined 1,024-token context.

## Measurement contract

Four client threads send eight synthetic English prompts per run. Each thread takes the next prompt when its previous stream completes. Three trials rotate the order of disabled, always-admit and second-touch policies. The model is warmed once and each run starts with an empty index, history and tensor store. Capacity is 32 blocks. Generation stops at EOS or six tokens. Every output sequence must match the first uncached run.

Client time to first token includes loopback connection setup, tokenization, lock wait, prefix restoration, forward execution, publication and delivery of the first JSON line. Queue time measures lock wait only. Inter-token gaps are differences between successive client reads. Throughput divides completed requests by total trial duration. P95 uses nearest rank over pooled observations. Each policy has only 24 requests, so tail estimates are exploratory.

The service accepts concurrent connections and serializes GPU execution. This experiment measures a single-user local service with short generations, synthetic repetition and closed-loop clients. Production batching, network distance, tenant isolation and sustained open-loop overload require separate evaluation.
