import json
import random
import tempfile
import unittest
from pathlib import Path

from cachelab.data import Request, read
from cachelab.learn import features, fit, score, targets, widths
from cachelab.replay import Cache, replay


class Tests(unittest.TestCase):
    def test_reference(self):
        # Independent explicit leaf selection by timestamp, with deeper ties first.
        rng = random.Random(992)
        for cap in range(12):
            fast = Cache(cap)
            slow = {}
            for t in range(500):
                seq = tuple(rng.randrange(3) for _ in range(rng.randrange(1, 9)))
                path = [seq[: i + 1] for i in range(len(seq))]
                n = sum(x in slow for x in path)
                self.assertEqual(fast.lookup(path), n)
                for x in path[:n]:
                    slow[x] = 2 * t
                k = rng.randrange(len(path) + 1)
                fast.publish(path[:k])
                for x in path[: min(k, cap)]:
                    slow[x] = 2 * t + 1
                while len(slow) > cap:
                    parents = {x[:-1] for x in slow}
                    leaf = min(set(slow) - parents, key=lambda x: (slow[x], -len(x)))
                    del slow[leaf]
                self.assertEqual(set(slow), set(fast.live))

    def test_delay_and_tail(self):
        rows = [Request(t, 513, (1,)) for t in [0, 0, 10]]
        self.assertEqual(replay(rows, [1] * 3, 1, 10)["hit_tokens"], 512)
        self.assertEqual(replay(rows, [1] * 3, 1)["hit_tokens"], 1024)
        self.assertEqual(replay(rows, [1] * 3, 0)["hit_tokens"], 0)

    def test_parent_identity(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "x"
            p.write_text(
                "\n".join(
                    json.dumps(
                        {"timestamp": i, "input_length": 1025, "hash_ids": [i, 42, 80]}
                    )
                    for i in range(2)
                )
            )
            a, b = read(p)
            self.assertEqual(len(a.path), 2)
            self.assertTrue(set(a.path).isdisjoint(b.path))

    def test_causal_and_censoring(self):
        rows = [Request(i, 512, (x,)) for i, x in enumerate([1, 2, 1, 3, 2])]
        self.assertEqual(targets(rows, 2), [[1], [0], [0]])
        self.assertEqual(list(features(rows[:3])), list(features(rows))[:3])

    def test_training(self):
        rows = [Request(i, 512, (1 if i % 2 else i + 10,)) for i in range(400)]
        model = fit(rows)
        self.assertLess(model["loss"][-1], model["loss"][0])
        self.assertEqual(widths(score(rows[:3], model), "second"), [0, 0, 0])
        self.assertEqual(widths(score(rows[:4], model), "second")[-1], 1)

    def test_report(self):
        for dataset in json.loads(Path("docs/report.json").read_text()).values():
            for r in dataset["runs"]:
                self.assertLessEqual(r["peak_blocks"], r["blocks"])
                self.assertLessEqual(r["hit_fraction"], r["unlimited"])
                self.assertAlmostEqual(
                    r["hit_tokens"] / dataset["tokens"], r["hit_fraction"]
                )
