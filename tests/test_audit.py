import json
import unittest
from pathlib import Path

from cachelab.audit import audit
from cachelab.data import Request


class Audit(unittest.TestCase):
    def test_future_cannot_change_choice(self):
        m = json.loads(Path("docs/model.json").read_text())
        early = [Request(i, 512, (1,)) for i in range(20)]
        hot = [Request(i, 512, (1,)) for i in range(20, 40)]
        cold = [Request(i, 512, (i,)) for i in range(20, 40)]
        a, b = [audit(early + x, m, 1, 0) for x in (hot, cold)]
        self.assertEqual(a["chosen"], b["chosen"])
        self.assertEqual(a["earlier"], b["earlier"])
        self.assertEqual(a["later"]["always"], 1)
        self.assertEqual(b["later"]["always"], 0)
