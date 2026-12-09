import json
import tempfile
import unittest
from pathlib import Path

from cachelab.trace_serving import window


class TraceServingTests(unittest.TestCase):
    def test_reuses_shared_path_and_retains_ineligible_arrivals(self):
        rows = [
            {"timestamp": t, "input_length": n, "output_length": o, "hash_ids": keys}
            for t, n, o, keys in (
                (1000, 514, 5, [7]),
                (1001, 514, 6, [7]),
                (1010, 1024, 10, [7, 8]),
                (1011, 1024, 11, [9, 8]),
            )
        ]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "trace.jsonl"
            path.write_text("".join(json.dumps(row) + "\n" for row in rows))
            args = (path, 0, 4, 2.0, 1034, list(range(41)))
            accepted, excluded = window(*args)
            self.assertEqual((accepted, excluded), window(*args))
        self.assertEqual([row[2] for row in accepted], [0, 0.0005, 0.005])
        self.assertEqual([row[4] for row in accepted], [5, 6, 10])
        self.assertEqual([len(row[3]) for row in accepted], [514, 514, 1024])
        self.assertEqual(accepted[0][3][:512], accepted[1][3][:512])
        self.assertEqual(accepted[0][3][:512], accepted[2][3][:512])
        self.assertEqual(excluded[0]["index"], 3)
        self.assertEqual(excluded[0]["status"], "ineligible")
