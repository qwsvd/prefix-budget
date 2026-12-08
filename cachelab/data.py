import hashlib
import json
import urllib.request
from pathlib import Path
from typing import NamedTuple

REV = "a2d8a51ebe3bbbd1cf405439054830a8097e6182"
HASH = {
    "conversation": "b8cbb061a85206d729d91cdc2981f43c9e0d99209dce588d3af5f7934408b9df",
    "synthetic": "bd070915a98fc0ed264d7cfef2ce746002eb3076a695ec31ba2674c0111ec131",
    "toolagent": "48a2db1a13d3bc05e6330140c64f604ba366df20d3c9e128b5c35a01c1fa5f71",
}


def fetch():
    Path("raw").mkdir(exist_ok=True)
    for name, digest in HASH.items():
        path = Path(f"raw/{name}.jsonl")
        if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() == digest:
            continue
        url = f"https://raw.githubusercontent.com/kvcache-ai/Mooncake/{REV}/FAST25-release/traces/{name}_trace.jsonl"
        with urllib.request.urlopen(url, timeout=90) as src:
            buf = src.read()
        if hashlib.sha256(buf).hexdigest() != digest:
            raise ValueError(name + " checksum")
        path.write_bytes(buf)


class Request(NamedTuple):
    time: int
    tokens: int
    path: tuple


def read(path):
    ids = {}
    rows = []
    with open(path, encoding="utf-8-sig") as f:
        for i, line in enumerate(f, 1):
            r = json.loads(line)
            t, n, h = r["timestamp"], r["input_length"], r["hash_ids"]
            if (
                type(t) != int
                or type(n) != int
                or n < 0
                or t < 0
                or (rows and t < rows[-1].time)
                or not isinstance(h, list)
                or len(h) < n // 512
            ):
                raise ValueError(f"Invalid or unsorted request at line {i}")
            parent = 0
            seq = []
            for key in h[: n // 512]:
                if type(key) not in (int, str):
                    raise ValueError("Expected scalar block ID")
                parent = ids.setdefault((parent, key), len(ids) + 1)
                seq.append(parent)
            rows.append(Request(t, n, tuple(seq)))
    if not rows or not sum(r.tokens for r in rows):
        raise ValueError("Empty token stream")
    return rows


if __name__ == "__main__":
    fetch()
