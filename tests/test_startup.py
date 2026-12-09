import importlib.util
import json
import unittest
from pathlib import Path
from types import SimpleNamespace

from cachelab.startup import summarize


class Startup(unittest.TestCase):
    @unittest.skipUnless(
        importlib.util.find_spec("torch"), "optional tensor dependencies"
    )
    def test_failed_capture_releases_slots(self):
        from micro.batch import Decoder

        live = {}

        def fail(jobs):
            live.update({j.slot: True for j in jobs})
            raise RuntimeError("capture failed")

        fake = SimpleNamespace(
            graphs={}, pages=SimpleNamespace(live=live, release=live.pop), step=fail
        )
        with self.assertRaisesRegex(RuntimeError, "capture failed"):
            Decoder.prewarm(fake, 4)
        self.assertFalse(live)
        live[0] = True
        with self.assertRaises(ValueError):
            Decoder.prewarm(fake, 4)
        self.assertTrue(live)

    def test_isolated_runs(self):
        data = json.loads(Path("docs/startup.json").read_text())
        self.assertEqual(len(data["runs"]), 9)
        reference = None
        for mode, summary in summarize(data).items():
            runs = [r for r in data["runs"] if r["mode"] == mode]
            self.assertEqual(len(runs), 3)
            self.assertGreaterEqual(
                summary["peak_extra_mib"], summary["after_extra_mib"]
            )
            for r in runs:
                self.assertEqual(r["ready_graphs"], 4 if mode == "prewarm" else 0)
                self.assertEqual(len(r["bursts"]), 2)
                for b in r["bursts"]:
                    self.assertEqual(b["graphs"], 0 if mode == "eager" else 4)
                    tokens = [row["tokens"] for row in b["requests"]]
                    self.assertEqual(len(tokens), 8)
                    if reference is None:
                        reference = tokens
                    self.assertEqual(tokens, reference)
