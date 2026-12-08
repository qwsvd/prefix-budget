"""Verify pinned public files before replacing local weights."""

import hashlib
import os
import shutil
import urllib.request
from pathlib import Path

REV = "7ae557604adf67be50417f59c2c2f167def9a775"
HASH = {
    "config.json": "18e18afcaccafade98daf13a54092927904649e1dd4eba8299ab717d5d94ff45",
    "tokenizer.json": "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539",
    "model.safetensors": "fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe",
}


def valid(path, digest):
    if not path.is_file():
        return False
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest() == digest


def main():
    root = Path(".weights")
    root.mkdir(exist_ok=True)
    host = os.getenv("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
    for name, digest in HASH.items():
        path = root / name
        if valid(path, digest):
            continue
        tmp = path.with_suffix(".part")
        print("Downloading", name, flush=True)
        with (
            urllib.request.urlopen(
                f"{host}/Qwen/Qwen2.5-0.5B-Instruct/resolve/{REV}/{name}", timeout=120
            ) as src,
            tmp.open("wb") as out,
        ):
            shutil.copyfileobj(src, out)
        if not valid(tmp, digest):
            raise ValueError("Checksum mismatch: " + name)
        tmp.replace(path)


if __name__ == "__main__":
    main()
