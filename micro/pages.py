"""Private decode pages owned by one scheduler on one CUDA stream."""

import torch

from .kernel import kernel_for_device

PAGE = 16


class Pages:
    def __init__(self, model):
        if (
            model.cache.device.type != "cuda"
            or model.cache.dtype != torch.float32
            or model.d > 128
            or len(model.idx) > 1024
        ):
            raise ValueError(
                "Paged attention requires CUDA FP32, head size <=128 and context <=1024"
            )
        self.model = model
        self.kernel = kernel_for_device(model.cache.device.index)
        self.live = {}
        self.free = []
        self.allocated = 0
        self.reuses = 0
        self.fused = True
        self.parallel = False
        self.tiled = False

    def ensure(self, slot, length):
        if not 1 <= length <= len(self.model.idx):
            raise ValueError("Invalid context length")
        pages = self.live.setdefault(slot, [])
        while len(pages) * PAGE < length:
            if self.free:
                pages.append(self.free.pop())
                self.reuses += 1
            else:
                shape = self.model.cache.shape
                pages.append(self.model.cache.new_empty((*shape[:3], PAGE, shape[-1])))
                self.allocated += 1
        return pages

    def restore(self, job):
        for i, page in enumerate(self.ensure(job.slot, job.position)):
            start = i * PAGE
            count = min(PAGE, job.position - start)
            page[:, :, :, :count].copy_(
                self.model.cache[:, :, :, start : start + count]
            )

    def release(self, slot):
        self.free.extend(self.live.pop(slot, []))

    def prepare(self, jobs, positions):
        pages = [self.ensure(j.slot, j.position + 1) for j in jobs]
        width = max(map(len, pages))
        addresses = [
            [p.data_ptr() for p in row] + [0] * (width - len(row)) for row in pages
        ]
        self.table = torch.tensor(addresses, device=positions.device, dtype=torch.int64)
        self.positions = positions.int()
        self.destinations = [
            row[-1][:, :, :, j.position % PAGE]
            for row, j in zip(pages, jobs, strict=True)
        ]

    def attention(self, layer, q, k, v):
        if self.fused:
            return self.kernel(
                q,
                self.table,
                self.positions,
                layer,
                self.model.g,
                (k, v),
                self.parallel,
                self.tiled,
            )
        for target, key, value in zip(self.destinations, k, v, strict=True):
            target[layer, 0].copy_(key)
            target[layer, 1].copy_(value)
        return self.kernel(q, self.table, self.positions, layer, self.model.g)
