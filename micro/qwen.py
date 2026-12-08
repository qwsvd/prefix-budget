"""Single-sequence Qwen2 inference with a transactional KV cursor."""

import json

import torch
import torch.nn.functional as F
from safetensors.torch import load_file


class Qwen:
    def __init__(self, root, capacity, device="cpu", weights=None):
        c = json.loads((root / "config.json").read_text())
        if c["model_type"] != "qwen2" or c.get("use_sliding_window"):
            raise ValueError("Expected full-attention Qwen2")
        if capacity > c["max_position_embeddings"]:
            raise ValueError("Context too long")
        raw = weights if weights is not None else load_file(root / "model.safetensors")
        self.w = {k: v.to(device=device, dtype=torch.float32) for k, v in raw.items()}
        self.device, self.eps = device, c["rms_norm_eps"]
        self.h, self.g = c["num_attention_heads"], c["num_key_value_heads"]
        self.d = d = c["hidden_size"] // self.h
        self.cache = torch.empty(
            c["num_hidden_layers"], 2, self.g, capacity, d, device=device
        )
        self.pos = 0
        self.idx = torch.arange(capacity, device=device)
        freq = c["rope_theta"] ** (-torch.arange(0, d, 2, device=device).float() / d)
        angle = torch.outer(self.idx.float(), freq).repeat(1, 2)
        self.cos, self.sin = angle.cos(), angle.sin()

    def rewind(self, n):
        if not 0 <= n <= self.pos:
            raise ValueError("Invalid cache cursor")
        self.pos = n

    def forward(self, ids, last=False, cache_only=False):
        start, end = self.pos, self.pos + len(ids)
        if not ids or end > len(self.idx):
            raise ValueError("Empty input or KV capacity exceeded")
        w = self.w
        x = w["model.embed_tokens.weight"][torch.tensor(ids, device=self.device)]
        mask = self.idx[:end] <= self.idx[start:end, None] if len(ids) > 1 else None

        def rotate(t):
            a, b = t.chunk(2, -1)
            return (
                t * self.cos[start:end] + torch.cat((-b, a), -1) * self.sin[start:end]
            )

        def norm(t, key):
            return (
                t
                * torch.rsqrt(t.square().mean(-1, keepdim=True) + self.eps)
                * w[key + ".weight"]
            )

        for i, (k, v) in enumerate(self.cache):
            p = f"model.layers.{i}."

            def linear(t, name, p=p):
                return F.linear(t, w[p + name + ".weight"], w.get(p + name + ".bias"))

            z = norm(x, p + "input_layernorm")
            q, key, val = [
                linear(z, "self_attn." + a + "_proj")
                .view(len(ids), -1, self.d)
                .transpose(0, 1)
                for a in "qkv"
            ]
            k[:, start:end], v[:, start:end] = rotate(key), val

            def expand(t):
                return t[:, :end].repeat_interleave(self.h // self.g, dim=0)

            att = F.scaled_dot_product_attention(
                rotate(q), expand(k), expand(v), attn_mask=mask
            )
            x = x + linear(
                att.transpose(0, 1).reshape(len(ids), -1), "self_attn.o_proj"
            )
            z = norm(x, p + "post_attention_layernorm")
            x = x + linear(
                F.silu(linear(z, "mlp.gate_proj")) * linear(z, "mlp.up_proj"),
                "mlp.down_proj",
            )
        self.pos = end
        if cache_only:
            return None
        x = norm(x[-1:] if last else x, "model.norm")
        return F.linear(x, w.get("lm_head.weight", w["model.embed_tokens.weight"]))

    def predict(self, ids, last=False):
        return self.forward(ids, last).argmax(-1).tolist()
