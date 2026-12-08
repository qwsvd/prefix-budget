import json
import random
import unittest
from pathlib import Path
from unittest.mock import patch

from cachelab.data import Request
from cachelab.learn import online_widths, score, widths


class Online(unittest.TestCase):
    def test_stream_matches_offline_with_history_eviction(self):
        rng = random.Random(89)
        rows = [
            Request(i, 512, tuple(rng.sample(range(30), rng.randrange(12))))
            for i in range(250)
        ]
        model = json.loads(Path("docs/model.json").read_text())
        with patch("cachelab.learn.HISTORY", 8):
            scores = score(rows, model)
            for policy in ["always", "second", "learned"]:
                self.assertEqual(
                    list(online_widths(iter(rows), model, policy)),
                    widths(scores, policy, model["threshold"]),
                )
            self.assertEqual(list(online_widths(rows, model, "none")), [0] * len(rows))
