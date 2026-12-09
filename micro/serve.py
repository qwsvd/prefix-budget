"""Loopback streaming server. Concurrent HTTP handlers share one serialized decoder."""

import argparse
import hashlib
import json
import struct
import threading
import time
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import torch
from tokenizers import Tokenizer

from .batch import QueueExpired
from .bridge import Index
from .fetch import HASH, valid
from .qwen import Qwen

BLOCK = 16
CONTEXT = 1024


def prefixes(ids):
    # Keep a final forward position even for exactly aligned prompts.
    digest = hashlib.sha256()
    path = []
    for end in range(BLOCK, len(ids), BLOCK):
        digest.update(struct.pack("<16I", *ids[end - BLOCK : end]))
        path.append(int.from_bytes(digest.digest()[:8], "little"))
    if len(set(path)) != len(path):
        raise ValueError("prefix collision")
    return path


class Engine:
    def __init__(self, weights, library, device, capacity, policy):
        if not all(valid(weights / k, v) for k, v in HASH.items()):
            raise ValueError("Verify model files with python -m micro.fetch")
        self.tokenizer = Tokenizer.from_file(str(weights / "tokenizer.json"))
        self.model = Qwen(weights, CONTEXT, device=device)
        self.library, self.capacity = library, capacity
        self.lock = threading.Lock()
        self.slots = threading.BoundedSemaphore(16)
        self.index = None
        self.reset(policy)

    def reset(self, policy):
        with self.lock:
            if self.index:
                self.index.close()
            self.index = Index(self.library, self.capacity)
            self.policy = policy
            self.blocks = {}
            self.history = OrderedDict()

    def admission(self, path):
        if self.policy == "none":
            return []
        if self.policy == "always":
            return path
        limit = len(path)
        for i, key in enumerate(path):
            if key not in self.history:
                limit = min(i, limit)
            self.history[key] = None
            self.history.move_to_end(key)
            if len(self.history) > 65536:
                self.history.popitem(last=False)
        return path[:limit]

    def prefill(self, ids, chunk=0, interleave=None):
        path = prefixes(ids) if self.policy != "none" else []
        admitted = self.admission(path)
        matched = self.index.acquire(1, path)
        try:
            for i, key in enumerate(path[:matched]):
                original, tensor = self.blocks[key]
                if original != ids[: (i + 1) * BLOCK]:
                    raise ValueError("prefix collision")
                self.model.cache[:, :, :, i * BLOCK : (i + 1) * BLOCK].copy_(tensor)
            self.model.pos = matched * BLOCK
            while (
                chunk and len(ids) - self.model.pos > chunk and interleave is not None
            ):
                start = self.model.pos
                self.model.forward(ids[start : start + chunk], cache_only=True)
                if not interleave():
                    break
            token = self.model.predict(ids[self.model.pos :], last=True)[0]
        finally:
            self.index.release(1)
        live = self.index.publish(admitted)
        self.blocks = {k: v for k, v in self.blocks.items() if k in live}
        for i, key in enumerate(admitted):
            if key in live and key not in self.blocks:
                end = (i + 1) * BLOCK
                self.blocks[key] = (
                    ids[:end],
                    self.model.cache[:, :, :, end - BLOCK : end].clone(),
                )
        return token, matched * BLOCK

    @torch.inference_mode()
    def stream(self, ids, count, send):
        start = time.perf_counter()
        with self.lock:
            waited = (time.perf_counter() - start) * 1000
            try:
                token, hits = self.prefill(ids)
                for i in range(count):
                    if i:
                        token = self.model.predict([token], last=True)[0]
                    send(
                        {
                            "token": token,
                            "queue_ms": waited,
                            "reused": hits,
                            "input_tokens": len(ids),
                        }
                    )
                    if token in (151643, 151645):
                        break
                send({"done": True})
            except (BrokenPipeError, ConnectionResetError, TimeoutError):
                raise
            except Exception:
                # Discard both stores together after a failed publication or CUDA operation.
                self.index.close()
                self.index = Index(self.library, self.capacity)
                self.blocks.clear()
                self.history.clear()
                raise


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def send_event(self, event):
        self.wfile.write((json.dumps(event) + "\n").encode())
        self.wfile.flush()

    def do_POST(self):
        if self.path != "/generate":
            return self.send_error(404)
        self.connection.settimeout(10)
        engine = self.server.engine
        if not engine.slots.acquire(blocking=False):
            return self.send_error(503)
        try:
            try:
                size = int(self.headers["Content-Length"])
                if not 0 < size <= 32768:
                    raise ValueError()
                body = json.loads(self.rfile.read(size))
                prompt = body["prompt"]
                count = body.get("max_tokens", 16)
                if (
                    not isinstance(prompt, str)
                    or type(count) != int
                    or not 1 <= count <= 128
                ):
                    raise ValueError()
                ids = engine.tokenizer.encode(prompt, add_special_tokens=False).ids
                if not ids or len(ids) + count > CONTEXT:
                    raise ValueError()
            except (ValueError, TypeError, KeyError):
                return self.send_error(
                    400, "Expected prompt and max_tokens within context"
                )
            started = False

            def send(event):
                nonlocal started
                if not started:
                    self.send_response(200)
                    self.send_header("Content-Type", "application/x-ndjson")
                    self.end_headers()
                    started = True
                self.send_event(event)

            try:
                engine.stream(ids, count, send)
            except QueueExpired:
                self.send_response(503)
                self.send_header("Content-Type", "application/json")
                self.send_header("Retry-After", "1")
                self.end_headers()
                self.wfile.write(b'{"error":"queue_timeout"}')
        except (ConnectionError, TimeoutError):
            pass
        finally:
            engine.slots.release()


def server(engine, port):
    http = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    http.engine = engine
    return http


def parser():
    p = argparse.ArgumentParser()
    p.add_argument("--library", required=True)
    p.add_argument("--weights", type=Path, default=Path(".weights"))
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    p.add_argument("--capacity", type=int, default=32)
    return p


def main():
    p = parser()
    p.add_argument("--policy", choices=["none", "always", "second"], default="second")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument(
        "--prefill-chunk",
        type=int,
        default=0,
        help="Maximum prompt slice while other requests decode",
    )
    p.add_argument(
        "--batch-size", type=int, default=0, help="1..16 enables continuous decoding"
    )
    p.add_argument("--paged", action="store_true")
    p.add_argument(
        "--parallel-attention",
        action="store_true",
        help="Experimental CUDA page staging and parallel value reduction",
    )
    p.add_argument(
        "--queue-ms",
        type=int,
        default=0,
        help="Maximum wait for a batch slot in ms (0 disables expiry)",
    )
    p.add_argument(
        "--tiled-attention",
        action="store_true",
        help="Experimental page-wise CUDA attention",
    )
    p.add_argument(
        "--grouped-prefill",
        action="store_true",
        help="Share KV heads during prompt processing (also serial decode)",
    )
    p.add_argument(
        "--packed",
        action="store_true",
        help="Pack QKV and gate/up projections at startup",
    )
    p.add_argument(
        "--cuda-graphs",
        action="store_true",
        help="Capture one decode graph per active batch size",
    )
    p.add_argument(
        "--prewarm-graphs",
        action="store_true",
        help="Capture all batch sizes before listening",
    )
    a = p.parse_args()
    if a.prewarm_graphs and not a.cuda_graphs:
        p.error("--prewarm-graphs requires --cuda-graphs")
    if a.cuda_graphs and not a.paged:
        p.error("--cuda-graphs requires --paged")
    if a.tiled_attention and (not a.paged or a.parallel_attention):
        p.error("--tiled-attention requires --paged and excludes --parallel-attention")
    if a.queue_ms < 0 or (a.queue_ms and not a.batch_size):
        p.error("--queue-ms needs a nonnegative budget and batching when enabled")
    if a.parallel_attention and not a.paged:
        p.error("--parallel-attention requires --paged")
    if a.paged and (not a.batch_size or a.device != "cuda"):
        p.error("--paged requires CUDA and --batch-size")
    engine = Engine(a.weights, a.library, a.device, a.capacity, a.policy)
    if a.packed:
        engine.model.pack_projections()
    engine.model.grouped_prefill = a.grouped_prefill
    from .batch import Scheduler

    if a.prefill_chunk < 0 or (a.prefill_chunk and not a.batch_size):
        p.error("Use a nonnegative chunk with --batch-size")
    scheduler = (
        Scheduler(engine, a.batch_size, a.prefill_chunk, a.paged, a.queue_ms)
        if a.batch_size
        else None
    )
    if a.cuda_graphs:
        scheduler.decoder.graphs = {}
    if a.parallel_attention:
        scheduler.decoder.pages.parallel = True
    if a.tiled_attention:
        scheduler.decoder.pages.tiled = True
    if a.prewarm_graphs:
        try:
            scheduler.decoder.prewarm(a.batch_size)
        except Exception:
            scheduler.close()
            engine.index.close()
            raise
    with server(scheduler or engine, a.port) as http:
        print("Listening on", http.server_address, flush=True)
        try:
            http.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            if scheduler:
                scheduler.close()
            engine.index.close()


if __name__ == "__main__":
    main()
