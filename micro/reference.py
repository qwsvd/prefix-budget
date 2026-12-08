"""Compare an independent Transformers decoder through the same HTTP handler."""

import concurrent.futures as cf
import json
import threading
import time
from pathlib import Path

import torch
import transformers

from .batch import Scheduler
from .compare import summarize
from .fetch import REV
from .load import prompts, request
from .serve import Engine, parser, server


class TransformersEngine:
    def __init__(self, weights, tokenizer):
        self.tokenizer = tokenizer
        self.lock = threading.Lock()
        self.slots = threading.BoundedSemaphore(16)
        self.model = (
            transformers.Qwen2ForCausalLM.from_pretrained(
                weights,
                local_files_only=True,
                dtype=torch.float32,
                attn_implementation="sdpa",
            )
            .to("cuda")
            .eval()
        )

    @torch.inference_mode()
    def stream(self, ids, count, send):
        start = time.perf_counter()
        with self.lock:
            wait = (time.perf_counter() - start) * 1000
            current = torch.tensor([ids], device="cuda")
            past = None
            for _ in range(count):
                output = self.model(
                    input_ids=current,
                    past_key_values=past,
                    use_cache=True,
                    logits_to_keep=1,
                )
                past = output.past_key_values
                current = output.logits[:, -1].argmax(-1, keepdim=True)
                token = current.item()
                send(
                    {
                        "token": token,
                        "queue_ms": wait,
                        "reused": 0,
                        "input_tokens": len(ids),
                    }
                )
                if token in (151643, 151645):
                    break
            send({"done": True})


def main():
    p = parser()
    p.add_argument("--out", type=Path, default=Path("local-reference.json"))
    a = p.parse_args()
    if a.device != "cuda":
        p.error("This paired run requires CUDA")
    engine = Engine(a.weights, a.library, a.device, a.capacity, "none")
    baseline = TransformersEngine(a.weights, engine.tokenizer)
    scheduler = Scheduler(engine, 4, paged=True)
    modes = ["transformers", "serial", "paged", "paged_cache"]
    items = [(i, text + " More detail." * (i % 4)) for i, text in enumerate(prompts())]
    budgets = [8, 4, 12, 6, 10, 5, 9, 7]
    cases = [
        {
            "id": i,
            "prompt": text,
            "input_ids": engine.tokenizer.encode(text, add_special_tokens=False).ids,
            "max_tokens": budgets[i],
        }
        for i, text in items
    ]
    report = {
        "model": "Qwen/Qwen2.5-0.5B-Instruct",
        "revision": REV,
        "device": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "dtype": "float32",
        "clients": 4,
        "capacity": a.capacity,
        "cases": cases,
        "runs": {m: [] for m in modes},
    }
    with server(baseline, 0) as http, cf.ThreadPoolExecutor(4) as pool:
        thread = threading.Thread(target=http.serve_forever, daemon=True)
        thread.start()
        url = f"http://127.0.0.1:{http.server_port}/generate"

        def send(item):
            return request(url, item, budgets[item[0]])

        try:
            for case, row in zip(cases, pool.map(send, items), strict=True):
                case["output_ids"] = row["tokens"]
                case["text"] = engine.tokenizer.decode(
                    row["tokens"], skip_special_tokens=True
                )
            for backend in (engine, scheduler):
                http.engine = backend
                list(pool.map(send, items))
            for trial in range(4):
                for mode in modes[trial:] + modes[:trial]:
                    engine.reset("always" if mode == "paged_cache" else "none")
                    http.engine = {
                        "transformers": baseline,
                        "serial": engine,
                        "paged": scheduler,
                        "paged_cache": scheduler,
                    }[mode]
                    start = time.perf_counter()
                    rows = list(pool.map(send, items))
                    elapsed = time.perf_counter() - start
                    for case, row in zip(cases, rows, strict=True):
                        if row["tokens"] != case["output_ids"] or row[
                            "input_tokens"
                        ] != len(case["input_ids"]):
                            raise RuntimeError(f"Mismatch in {mode} case {case['id']}")
                    report["runs"][mode].append({"seconds": elapsed, "requests": rows})
                    print(trial, mode, round(elapsed, 3), flush=True)
        finally:
            http.shutdown()
            thread.join()
            scheduler.close()
            engine.index.close()
    report["summary"] = {m: summarize(runs) for m, runs in report["runs"].items()}
    a.out.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    main()
