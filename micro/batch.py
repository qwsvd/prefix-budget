"""One GPU owner, independent sequence slots and token-boundary admission."""

import queue
import threading
import time
from collections import Counter
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F


class Decoder:
    def __init__(self, model, size, paged=False):
        self.model = model
        self.pages = None
        if paged:
            from .pages import Pages

            self.pages = Pages(model)
            return
        shape = model.cache.shape
        self.storage = model.cache.new_zeros((*shape[:2], size, *shape[2:]))

    def step(self, jobs):
        m = self.model
        weights = m.w

        def tensor(values):
            return torch.tensor(values, device=m.device)

        slots = tensor([j.slot for j in jobs])
        positions = tensor([j.position for j in jobs])
        end = max(j.position for j in jobs) + 1
        mask = m.idx[None, None, None, :end] <= positions[:, None, None, None]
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

        x = weights["model.embed_tokens.weight"][tensor([j.token for j in jobs])]
        if self.pages:
            self.pages.prepare(jobs, positions)
        for i in range(m.cache.shape[0]):
            prefix = f"model.layers.{i}."

            def linear(x, name, prefix=prefix):
                return F.linear(
                    x,
                    weights[prefix + name + ".weight"],
                    weights.get(prefix + name + ".bias"),
                )

            z = norm(x, prefix + "input_layernorm")
            q, k, v = [
                linear(z, "self_attn." + name + "_proj").view(len(jobs), -1, m.d)
                for name in "qkv"
            ]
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
            x = x + linear(
                F.silu(linear(z, "mlp.gate_proj")) * linear(z, "mlp.up_proj"),
                "mlp.down_proj",
            )
        logits = F.linear(
            norm(x, "model.norm"),
            weights.get("lm_head.weight", weights["model.embed_tokens.weight"]),
        )
        return logits.argmax(-1).tolist()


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


class Scheduler:
    def __init__(self, engine, size, chunk=0, paged=False):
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
        self.pending = queue.Queue()
        self.histogram = Counter()
        self.guard = threading.Lock()
        self.closed = False
        self.thread = threading.Thread(target=self.worker, daemon=True)
        self.thread.start()

    def close(self):
        with self.guard:
            self.closed = True
            self.pending.put(None)
        self.thread.join()

    def stream(self, ids, count, send):
        job = Job(ids, count)
        with self.guard:
            if self.closed:
                raise RuntimeError("scheduler closed")
            self.pending.put(job)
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
                    try:
                        job = self.pending.get(block=not active)
                    except queue.Empty:
                        job = False
                    if job is None:
                        stopping = True
                    elif job and not job.cancelled.is_set():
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
                while not self.pending.empty():
                    job = self.pending.get_nowait()
                    if job is not None:
                        active.append(job)
            for job in active:
                if job.slot >= 0:
                    self.recycle(job.slot)
                job.events.put(error)
