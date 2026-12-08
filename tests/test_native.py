import os
import random
import unittest

from cachelab.data import Request
from cachelab.native import check, native
from cachelab.replay import replay


@unittest.skipUnless(
    os.getenv("PREFIX_REPLAY"), "Set PREFIX_REPLAY to the compiled binary"
)
class Native(unittest.TestCase):
    def test_random_paths(self):
        rng = random.Random(91)
        rows = []
        limits = []
        keys = {}
        for i in range(1000):
            path = []
            parent = 0
            for _ in range(rng.randrange(13)):
                parent = keys.setdefault((parent, rng.randrange(3)), len(keys) + 1)
                path.append(parent)
            rows.append(Request(i // 4, 512 * len(path) + 1, tuple(path)))
            limits.append(rng.randrange(len(path) + 1))
        configs = [(c, d) for c in [0, 1, 2, 5, 16, 256] for d in [0, 1, 7, 10000]]
        for (c, d), actual in zip(
            configs,
            native(os.environ["PREFIX_REPLAY"], rows, limits, configs, 1),
            strict=True,
        ):
            check(replay(rows, limits, c, d, detail=True), actual)

    def test_invalid(self):
        with self.assertRaises(RuntimeError):
            native(
                os.environ["PREFIX_REPLAY"], [Request(0, 512, (1,))], [2], [(1, 0)], 1
            )
