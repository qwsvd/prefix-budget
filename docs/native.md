# Native cache engine

[Header](../native/cache.hpp) · [Replay driver](../native/replay.cpp) · [Measurements](native.json)

## Build and verify

Use a C++17 compiler with polymorphic memory resources, CMake 3.15+ and the Python dependencies in the repository root.

```sh
cmake -S native -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release
ctest --test-dir build -C Release --output-on-failure
PREFIX_REPLAY=build/prefix-replay python -m unittest discover -s tests -v
python -m cachelab.native build/prefix-replay --out local-native.json
```

With Visual Studio's multi-configuration generator use `build/Release/prefix-replay.exe`. In PowerShell set `$env:PREFIX_REPLAY='build/Release/prefix-replay.exe'` before running unittest. The differential harness downloads the same pinned traces as the Python benchmark.

## Storage contract

The caller supplies paths of parent-qualified integer IDs in a single compatible model and tenant namespace. The engine stores metadata. A production caller would also own tensor slots, device completion events and request scheduling. All calls on an instance must be serialized.

An ordered list tracks recency. A hash index maps each ID to its list iterator and active reader count. Touches run from leaf to root, keeping ancestors newer than descendants. A new path first protects shared ancestors, evicts sufficient unpinned entries, then inserts missing IDs. The resident count stays within capacity throughout the update. Lookup costs expected O(depth). Publication also scans evicted and skipped pinned entries, up to O(capacity).

Use `acquire(request_id, path)` to pin the longest resident prefix. A second request can pin the same entries. Each outstanding request owns one reference per matched block. Call `release(request_id)` after completion or cancellation once all device reads finish. Duplicate active IDs throw. Releasing an absent ID returns false. Use unique IDs across outstanding callbacks to prevent a stale cancellation from releasing a later request.

A pinned descendant implies all its ancestors are pinned. Publication counts pinned entries outside the proposed path. If the union cannot fit, it returns false before changing recency or evicting anything. Otherwise it skips pinned victims. A path exceeding capacity is truncated to its first capacity blocks. The API does not promise recovery from allocation failure. The supplied lifecycle test covers shared readers, duplicate IDs, cancellation, pressure rejection and later reuse.

## What was measured

The public traces do not describe reader lifetimes. The measured replay uses ordinary lookup and delayed publication without active pins. The lifecycle test exercises pinning separately. One C++ replay configuration and its Python counterpart consume identical paths, limits, capacities, tie order and publication delays. Every request's token hit count, plus total evictions and peak occupancy, must agree.

The 144 configurations contain **1,440,384 request comparisons**. They reuse the same three evaluation streams. These comparisons are correlated. The timing sweep ran on Windows, Ryzen 7 6800H, MSVC 19.44 with /O2 and Python 3.14.3. Background load, power and temperature were uncontrolled.

- Throughput divides request count by median elapsed time over five whole replays. Parsing, feature extraction, admission scoring, process startup and result serialization are outside both timers. The native loop includes final publication drainage and recording hits. Python also constructs its queue and summary. The ratio compares these implementations, including their different data structures and bookkeeping.
- P50 and P99 use nearest ranks from a separate instrumented native pass. Each sample covers due publications followed by one lookup and recording its hits. Final queue drainage is excluded from these percentiles. Sub-microsecond values are sensitive to clock granularity.
- Peak bytes count live allocation requests routed through the cache memory resource, including list nodes and hash buckets. The metric excludes allocator overhead, stack objects, process memory, input paths and KV tensor payloads. Library implementations can differ.
- The native driver reads a preloaded ordered trace with a publication cursor. It has no scheduler, network, model or GPU in the timed loop. Requests/s here measures replay throughput only.

## Protocol for a new binding

The first line holds request count, configuration count and repeat count. Each request line holds arrival milliseconds, admitted depth, path length and parent-qualified IDs. Each configuration line holds capacity and delay milliseconds. One JSON object per configuration reports timings, memory and per-request hit tokens. Input paths must be valid, trusted and consistently interned. See [the Python harness](../cachelab/native.py) for a complete example.
