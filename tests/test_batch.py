import importlib.util
import json
import tempfile
import unittest
from pathlib import Path


class Batch(unittest.TestCase):
    def test_chunk_sweeps(self):
        for name in ("chunks", "chunks-long"):
            report = json.loads(Path("docs", name + ".json").read_text())
            for chunk, runs in report["runs"].items():
                self.assertEqual(len(runs), 4)
                for run in runs:
                    self.assertEqual(
                        [r["tokens"] for r in run["requests"]], report["reference"]
                    )
                    if chunk == "0":
                        self.assertEqual(run["interruptions"], 0)
                    steps = sum(int(k) * v for k, v in run["batch_steps"].items())
                    self.assertEqual(
                        steps, sum(len(ids) - 1 for ids in report["reference"])
                    )
                if name == "chunks-long" and chunk != "0":
                    self.assertGreater(sum(r["interruptions"] for r in runs), 0)

    def test_archive(self):
        report = json.loads(Path("docs/batch.json").read_text())
        for mode, runs in report["runs"].items():
            self.assertEqual(len(runs), 4)
            for run in runs:
                rows = run["requests"]
                self.assertEqual([r["tokens"] for r in rows], report["reference"])
                if mode == "continuous":
                    histogram = run["batch_steps"]
                    self.assertGreater(max(map(int, histogram)), 1)
                    self.assertEqual(
                        sum(int(k) * v for k, v in histogram.items()),
                        sum(len(r["tokens"]) - 1 for r in rows),
                    )

    @unittest.skipUnless(
        importlib.util.find_spec("torch") and importlib.util.find_spec("safetensors"),
        "optional tensor dependencies",
    )
    def test_mixed_positions_and_dirty_slots(self):
        import torch

        from micro.batch import Decoder, Job
        from micro.qwen import Qwen

        torch.manual_seed(17)
        torch.set_num_threads(1)
        config = {
            "model_type": "qwen2",
            "max_position_embeddings": 32,
            "rms_norm_eps": 1e-6,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "hidden_size": 8,
            "num_hidden_layers": 2,
            "rope_theta": 10000,
        }
        weights = {
            "model.embed_tokens.weight": torch.randn(41, 8),
            "model.norm.weight": torch.ones(8),
        }
        for i in range(2):
            prefix = f"model.layers.{i}."
            for name in ("input_layernorm", "post_attention_layernorm"):
                weights[prefix + name + ".weight"] = torch.ones(8)
            for name, width in zip("qkvo", [8, 4, 4, 8], strict=True):
                weights[prefix + "self_attn." + name + "_proj.weight"] = (
                    torch.randn(width, 8) / 3
                )
            for name in ("gate", "up", "down"):
                weights[prefix + "mlp." + name + "_proj.weight"] = torch.randn(8, 8) / 3
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "config.json").write_text(json.dumps(config))
            model = Qwen(root, 32, weights=weights)
            sequence = [2, 4, 6, 8, 10, 12, 14]
            expected = model.forward(sequence, last=True)
            model.pos = 0
            self.assertIsNone(model.forward(sequence[:3], cache_only=True))
            self.assertIsNone(model.forward(sequence[3:6], cache_only=True))
            torch.testing.assert_close(model.forward(sequence[6:], last=True), expected)
            model.pos = 0
            baseline = model.forward(sequence)
            model.pack_projections()
            self.assertEqual(
                model.w["model.layers.0.self_attn.qkv.weight"].data_ptr(),
                model.w["model.layers.0.self_attn.q_proj.weight"].data_ptr(),
            )
            for grouped in (False, True):
                model.grouped_prefill = grouped
                model.pos = 0
                actual = torch.cat(
                    [
                        model.forward(sequence[:3]),
                        model.forward(sequence[3:6]),
                        model.forward(sequence[6:]),
                    ]
                )
                torch.testing.assert_close(actual, baseline, rtol=2e-5, atol=2e-5)
            model.grouped_prefill = False
            decoder = Decoder(model, 4)
            decoder.storage.fill_(19)
            jobs = []
            for slot, ids in [(3, [1, 2]), (0, [9, 8, 7, 6, 5]), (2, [4])]:
                model.pos = 0
                token = model.predict(ids, last=True)[0]
                decoder.storage[:, :, slot, :, : len(ids)].copy_(
                    model.cache[:, :, :, : len(ids)]
                )
                jobs.append(Job(ids, 5, slot=slot, position=len(ids), token=token))
            for _ in range(4):
                result = decoder.step(jobs)
                for job, token in zip(jobs, result, strict=True):
                    job.ids.append(job.token)
                    model.pos = 0
                    self.assertEqual(token, model.predict(job.ids, last=True)[0])
                    job.position += 1
                    job.token = token
                jobs.reverse()


@unittest.skipUnless(importlib.util.find_spec("torch"), "optional tensor dependencies")
class QueueBudget(unittest.TestCase):
    def test_timeout_removes_work_and_admitted_request_can_finish(self):
        import threading
        from concurrent.futures import ThreadPoolExecutor
        from types import SimpleNamespace
        from unittest.mock import patch

        from micro.batch import QueueExpired, Scheduler

        entered, release = threading.Event(), threading.Event()
        seen = []

        def prefill(ids, *args):
            seen.append(ids)
            entered.set()
            if not release.wait(5):
                raise RuntimeError("test stalled")
            return 7, 0

        engine = SimpleNamespace(
            tokenizer=None,
            slots=None,
            model=None,
            lock=threading.Lock(),
            prefill=prefill,
        )
        with patch("micro.batch.Decoder"):
            scheduler = Scheduler(engine, 1, queue_ms=40)
        events = []
        try:
            with ThreadPoolExecutor(1) as pool:
                first = pool.submit(scheduler.stream, [1], 1, events.append)
                try:
                    self.assertTrue(entered.wait(3))
                    with self.assertRaises(QueueExpired):
                        scheduler.stream([2], 1, events.append)
                    self.assertFalse(scheduler.pending)
                finally:
                    release.set()
                first.result(timeout=3)
            scheduler.stream([3], 1, events.append)
        finally:
            scheduler.close()
        self.assertEqual(seen, [[1], [3]])
        self.assertEqual([e.get("token") for e in events], [7, None, 7, None])

    def test_reject_negative_budget(self):
        from micro.batch import Scheduler

        with self.assertRaises(ValueError):
            Scheduler(None, 1, queue_ms=-1)


class OverloadArchive(unittest.TestCase):
    def test_account_for_every_arrival(self):
        report = json.loads(Path("docs/overload.json").read_text())
        for budget, trials in report["runs"].items():
            self.assertEqual(len(trials), 4)
            first = []
            for trial in trials:
                self.assertEqual(len(trial), 24)
                for i, row in enumerate(trial):
                    if row["status"] == 503:
                        self.assertNotEqual(budget, "0")
                        continue
                    self.assertEqual(row["status"], 200)
                    self.assertEqual(row["tokens"], report["reference"][i % 8])
                    first.append(row["arrival_ms"][0])
            summary = report["summary"][budget]
            self.assertEqual(summary["offered"], 96)
            self.assertEqual(summary["completed"], len(first))
            self.assertEqual(summary["rejected"], 96 - len(first))
            self.assertEqual(
                summary["first_within_400_ms"], sum(t <= 400 for t in first)
            )


class ProjectionArchive(unittest.TestCase):
    def test_phase_samples_and_tokens(self):
        for name in ("packed", "packed-long", "grouped", "grouped-long"):
            report = json.loads(Path("docs", name + ".json").read_text())
            for trials in report["runs"].values():
                self.assertEqual(len(trials), 4)
                for trial in trials:
                    self.assertEqual(
                        [r["tokens"] for r in trial["requests"]], report["reference"]
                    )
                    phases = trial["worker_ms"]
                    self.assertEqual(len(phases["prefill"]), 8)
                    self.assertTrue(phases["decode"])
                    self.assertTrue(
                        all(t > 0 for times in phases.values() for t in times)
                    )
