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
