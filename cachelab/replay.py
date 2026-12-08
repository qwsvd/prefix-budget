from collections import OrderedDict, deque


class Cache:
    def __init__(self, capacity):
        if capacity < 0:
            raise ValueError("negative capacity")
        self.capacity = capacity
        self.live = OrderedDict()
        self.evictions = 0
        self.peak = 0

    def lookup(self, path):
        n = 0
        for key in path:
            if key not in self.live:
                break
            n += 1
        for key in reversed(path[:n]):
            self.live.move_to_end(key)
        return n

    def publish(self, path):
        # Ancestors are touched last. The oldest entry must be a leaf.
        for key in reversed(path[: self.capacity]):
            self.live[key] = None
            self.live.move_to_end(key)
        while len(self.live) > self.capacity:
            self.live.popitem(last=False)
            self.evictions += 1
        self.peak = max(self.peak, len(self.live))


def replay(rows, limits, capacity, delay=0, detail=False):
    if delay < 0 or len(rows) != len(limits):
        raise ValueError("Invalid replay parameters")
    cache = Cache(capacity)
    pending = deque()
    hits = total = any_hit = 0
    per = []
    for r, k in zip(rows, limits):
        if not 0 <= k <= len(r.path):
            raise ValueError("Invalid admission depth")
        while pending and pending[0][0] <= r.time:
            cache.publish(pending.popleft()[1])
        n = cache.lookup(r.path)
        hits += n * 512
        any_hit += int(n > 0)
        total += r.tokens
        if detail:
            per.append(n * 512)
        if k:
            pending.append((r.time + delay, r.path[:k]))
    while pending:
        cache.publish(pending.popleft()[1])
    result = {
        "hit_tokens": hits,
        "input_tokens": total,
        "hit_fraction": hits / total,
        "requests_with_hits": any_hit,
        "evictions": cache.evictions,
        "peak_blocks": cache.peak,
    }
    if detail:
        result["per_request"] = per
    return result
