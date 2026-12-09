"""One GPU owner, independent sequence slots and token-boundary admission."""

import queue
import threading
import time
from collections import Counter, OrderedDict
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F


class Decoder:
    def __init__(self, model, size, paged=False):
        self.graphs = None
        self.replays = Counter()
        self.model = model
        self.pages = None
        if paged:
            from .pages import Pages

            self.pages = Pages(model)
            return
        shape = model.cache.shape
        self.storage = model.cache.new_zeros((*shape[:2], size, *shape[2:]))

    @torch.inference_mode()
    def prewarm(self, size):
        """Run before admitting requests. Position zero reads only the new KV."""
        if (
            self.graphs is None
            or not self.pages
            or self.pages.live
            or not 1 <= size <= 16
        ):
            raise ValueError("Prewarm requires idle paged graphs and 1..16 slots")
        for batch in range(1, size + 1):
            jobs = [Job([], 1, slot=i) for i in range(batch)]
            try:
                self.step(jobs)
            finally:
                for job in jobs:
                    if job.slot in self.pages.live:
                        self.pages.release(job.slot)
        self.replays.clear()

    def step(self, jobs):
        m = self.model
        positions = torch.tensor([j.position for j in jobs], device=m.device)
        tokens = torch.tensor([j.token for j in jobs], device=m.device)
        if self.pages:
            self.pages.prepare(jobs, positions)
            if self.graphs is not None:
                return self.replay(tokens, positions)
            return self.forward(tokens, positions).tolist()
        slots = torch.tensor([j.slot for j in jobs], device=m.device)
        end = max(j.position for j in jobs) + 1
        mask = m.idx[None, None, None, :end] <= positions[:, None, None, None]
        return self.forward(tokens, positions, slots, end, mask).tolist()

    def replay(self, tokens, positions):
        # The graph owns stable input addresses. Only the contents of the
        # page table change as slots move, grow and return to the allocator.
        pages = self.pages
        if not pages.fused:
            raise ValueError("Graph replay requires fused paged append")
        batch = len(tokens)
        width = pages.table.shape[1]
        key = (batch, pages.parallel, pages.tiled, self.model.packed)
        if key not in self.graphs:
            from .pages import PAGE

            columns = (len(self.model.idx) + PAGE - 1) // PAGE
            table = pages.table.new_zeros((batch, columns))
            table[:, :width].copy_(pages.table)
            pages.table = table
            stream = torch.cuda.Stream(device=tokens.device)
            current = torch.cuda.current_stream(tokens.device)
            stream.wait_stream(current)
            with torch.cuda.stream(stream):
                # Rewriting the same newest KV is idempotent. Earlier rows
                # are immutable and the kernel reads the newest KV directly.
                for _ in range(3):
                    self.forward(tokens, positions)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream):
                    output = self.forward(tokens, positions)
            current.wait_stream(stream)
            self.graphs[key] = (
                graph,
                tokens,
                positions,
                pages.positions,
                table,
                output,
            )
        else:
            graph, ids, pos, pos32, table, output = self.graphs[key]
            ids.copy_(tokens)
            pos.copy_(positions)
            pos32.copy_(pages.positions)
            # Positions bound every kernel read, including after a shorter batch.
            table[:, :width].copy_(pages.table)
        graph.replay()
        self.replays[batch] += 1
        return output.tolist()

    def forward(self, tokens, positions, slots=None, end=None, mask=None):
        m = self.model
        weights = m.w
        cosine = m.cos[positions, None, :]
        sine = m.sin[positions, None, :]

        def rotate(x):
            a, b = x.chunk(2, -1)
            return x * cosine + torch.cat((-b, a), -1) * sine

        def norm(x, key):
            return (
                x
                * torch.rsqrt(x.square().mean(-1, keepdim=True) + m.eps)
                * weights[key + ".weight"]
            )

        x = weights["model.embed_tokens.weight"][tokens]
        for i in range(m.cache.shape[0]):
            prefix = f"model.layers.{i}."

            def linear(x, name, prefix=prefix):
                return F.linear(
                    x,
                    weights[prefix + name + ".weight"],
                    weights.get(prefix + name + ".bias"),
                )

            z = norm(x, prefix + "input_layernorm")
            q, k, v = [t.view(len(tokens), -1, m.d) for t in m.projections(linear, z)]
            if self.pages:
                attention = self.pages.attention(i, rotate(q), rotate(k), v)
            else:
                keys, values = self.storage[i]
                keys[slots, :, positions, :] = rotate(k)
                values[slots, :, positions, :] = v

                def gather(cache):
                    return (
                        cache[:, :, :end]
                        .index_select(0, slots)
                        .repeat_interleave(m.h // m.g, dim=1)
                    )

                attention = F.scaled_dot_product_attention(
                    rotate(q).unsqueeze(2), gather(keys), gather(values), attn_mask=mask
                )
            x = x + linear(attention.flatten(1), "self_attn.o_proj")
            z = norm(x, prefix + "post_attention_layernorm")
            x = x + m.mlp(linear, z)
        logits = F.linear(
            norm(x, "model.norm"),
            weights.get("lm_head.weight", weights["model.embed_tokens.weight"]),
        )
        return logits.argmax(-1)


@dataclass
class Job:
    ids: list
    remaining: int
    submitted: float = field(default_factory=time.perf_counter)
    events: queue.Queue = field(default_factory=queue.Queue)
    cancelled: threading.Event = field(default_factory=threading.Event)
    slot: int = -1
    position: int = 0
    token: int = 0
    hits: int = 0
    waited: float = 0
    expired: bool = False

    def emit(self, token):
        self.token = token
        self.remaining -= 1
        self.events.put(
            {
                "token": token,
                "queue_ms": self.waited,
                "reused": self.hits,
                "input_tokens": len(self.ids),
            }
        )
        if self.remaining == 0 or token in (151643, 151645):
            self.events.put({"done": True})
            return False
        return True


class QueueExpired(Exception):
    """The request left the queue before receiving a decode slot."""


class Scheduler:
    def __init__(self, engine, size, chunk=0, paged=False, queue_ms=0):
        if queue_ms < 0:
            raise ValueError("negative queue budget")
        self.queue_ms = queue_ms
        if chunk < 0:
            raise ValueError("negative chunk")
        self.chunk = chunk
        self.interruptions = 0
        if not 1 <= size <= 16:
            raise ValueError("batch size must be 1..16")
        self.engine = engine
        self.tokenizer, self.slots = engine.tokenizer, engine.slots
        self.decoder = Decoder(engine.model, size, paged)
        self.free = list(range(size))
        self.pending = OrderedDict()
        self.histogram = Counter()
        self.guard = threading.Condition()
        self.closed = False
        self.thread = threading.Thread(target=self.worker, daemon=True)
        self.thread.start()

    def close(self):
        with self.guard:
            self.closed = True
            self.guard.notify_all()
        self.thread.join()

    def stream(self, ids, count, send):
        job = Job(ids, count)
        with self.guard:
            if self.closed:
                raise RuntimeError("scheduler closed")
            key = id(job)
            self.pending[key] = job
            self.guard.notify_all()
            # Removal and admission share one lock. A timed-out caller can
            # never race the worker into processing a rejected request.
            while self.queue_ms and key in self.pending:
                remaining = self.queue_ms / 1000 - (time.perf_counter() - job.submitted)
                if remaining <= 0:
                    del self.pending[key]
                    raise QueueExpired()
                self.guard.wait(remaining)
            if job.expired:
                raise QueueExpired()
        try:
            while True:
                event = job.events.get()
                if isinstance(event, Exception):
                    raise RuntimeError("GPU worker failed") from event  # noqa: TRY004
                send(event)
                if event.get("done"):
                    return
        finally:
            job.cancelled.set()

    def recycle(self, slot):
        if self.decoder.pages:
            self.decoder.pages.release(slot)
        self.free.append(slot)

    def advance(self, active):
        # Position zero belongs to the prompt currently being filled.
        ready = []
        for job in active.copy():
            if not job.position:
                continue
            if job.cancelled.is_set():
                active.remove(job)
                self.recycle(job.slot)
            else:
                ready.append(job)
        if ready:
            self.histogram[len(ready)] += 1
            for job, token in zip(ready, self.decoder.step(ready), strict=True):
                job.position += 1
                if not job.emit(token):
                    active.remove(job)
                    self.recycle(job.slot)
        return any(job.position for job in active)

    @torch.inference_mode()
    def worker(self):
        active = []

        def interleave():
            self.interruptions += 1
            return self.advance(active)

        stopping = False
        try:
            while active or not stopping:
                # Admit at most one prefill between decode steps to bound interference.
                if self.free and not stopping:
                    with self.guard:
                        if not active:
                            self.guard.wait_for(lambda: self.pending or self.closed)
                        job = None
                        while self.pending:
                            _, candidate = self.pending.popitem(last=False)
                            self.guard.notify_all()
                            age = (time.perf_counter() - candidate.submitted) * 1000
                            if self.queue_ms and age >= self.queue_ms:
                                candidate.expired = True
                                continue
                            job = candidate
                            break
                        stopping = self.closed and not self.pending
                    if job and not job.cancelled.is_set():
                        job.slot = self.free.pop()
                        active.append(job)
                        with self.engine.lock:
                            job.waited = (time.perf_counter() - job.submitted) * 1000
                            token, job.hits = self.engine.prefill(
                                job.ids,
                                self.chunk if len(active) > 1 else 0,
                                interleave,
                            )
                            job.position = len(job.ids)
                            if self.decoder.pages:
                                self.decoder.pages.restore(job)
                            else:
                                self.decoder.storage[
                                    :, :, job.slot, :, : job.position
                                ].copy_(
                                    self.engine.model.cache[:, :, :, : job.position]
                                )
                        if not job.emit(token):
                            active.remove(job)
                            self.recycle(job.slot)
                self.advance(active)
        except Exception as error:  # noqa: BLE001 - propagate worker failures to every waiting reader
            with self.guard:
                self.closed = True
                active.extend(self.pending.values())
                self.pending.clear()
                self.guard.notify_all()
            for job in active:
                if job.slot >= 0:
                    self.recycle(job.slot)
                job.events.put(error)
