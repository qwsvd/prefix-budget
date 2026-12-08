import json
import os
import unittest
from pathlib import Path

from micro.bridge import Index


class Integration(unittest.TestCase):
    @unittest.skipUnless(
        os.getenv("PREFIX_LIBRARY"), "Set PREFIX_LIBRARY to the shared library"
    )
    def test_shared_slots(self):
        index = Index(os.environ["PREFIX_LIBRARY"], 2)
        try:
            large = 2**64 - 1
            self.assertEqual(index.publish([large, 2]), {large, 2})
            self.assertEqual(index.acquire(1, [large, 3]), 1)
            self.assertEqual(index.acquire(2, [large, 2]), 2)
            index.release(2)
            with self.assertRaises(RuntimeError):
                index.publish([4, 5])
            index.release(1)
            self.assertEqual(index.publish([4, 5]), {4, 5})
        finally:
            index.close()

    def test_service_archive(self):
        report = json.loads(Path("docs/service.json").read_text())
        expected = None
        for mode, runs in report["runs"].items():
            self.assertEqual(len(runs), 3)
            for run in runs:
                self.assertEqual(len(run["requests"]), 8)
                outputs = []
                for row in run["requests"]:
                    self.assertEqual(len(row["tokens"]), len(row["arrival_ms"]))
                    self.assertLessEqual(row["queue_ms"], row["arrival_ms"][0])
                    if mode == "none":
                        self.assertEqual(row["reused"], 0)
                    outputs.append(row["tokens"])
                if expected is None:
                    expected = outputs
                self.assertEqual(outputs, expected)
