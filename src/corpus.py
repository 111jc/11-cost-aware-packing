"""Pinned CPython manuals, document-disjoint splits and reproducible optimizer windows."""
import hashlib
import json
import random
import re
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
REV = "60403a5409ff2c3f3b07dd2ca91a7a3e096839c7"
DOCS = {
    "library": {
        "dev_train": "pprint string enum pathlib",
        "dev_eval": "textwrap heapq",
        "train": "collections itertools functools statistics argparse decimal dataclasses copy",
        "eval": "bisect operator fractions random",
    },
    "howto": {
        "dev_train": "argparse descriptor sorting functional",
        "dev_eval": "unicode ipaddress",
        "train": "logging regex sockets annotations enum mro timerfd instrumentation",
        "eval": "logging-cookbook isolating-extensions free-threading-python perf_profiling",
    },
}
# All keys refer to distinct source files, including across folds.
DOMAINS = tuple(DOCS)
ALPHABET = " abcdefghijklmnopqrstuvwxyz0123456789.,:;_-()/[]{}=+*'\"!?@#$%&<>"
V = len(ALPHABET) + 1
TABLE = {s: i + 1 for i, s in enumerate(ALPHABET)}
CAP = 256
WINDOW = 24
SHIFT_AT = 9

def digest(b):
    return hashlib.sha256(b).hexdigest()

def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

def files():
    return [(domain, fold, f"Doc/{domain}/{name}.rst") for domain, splits in DOCS.items()
            for fold, names in splits.items() for name in names.split()]

def fetch():
    manifest = DATA / "documents.json"
    prior = {r["path"]: r["sha256"] for r in json.loads(manifest.read_text())} if manifest.exists() else {}
    entries = files()
    assert len({e[2] for e in entries}) == len(entries)
    def one(entry):
        domain, fold, path = entry
        target = DATA / "upstream" / path
        url = f"https://raw.githubusercontent.com/python/cpython/{REV}/{path}"
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(urllib.request.urlopen(url, timeout=40).read())
        h = digest(target.read_bytes())
        if path in prior and prior[path] != h:
            raise ValueError(f"Source hash mismatch: {path}")
        return dict(domain=domain, fold=fold, path=path, url=url, sha256=h)
    rows = list(ThreadPoolExecutor(6).map(one, entries))
    save(manifest, rows)
    license_file = DATA / "upstream" / "LICENSE"
    if not license_file.exists():
        license_file.write_bytes(urllib.request.urlopen(
            f"https://raw.githubusercontent.com/python/cpython/{REV}/LICENSE", timeout=40).read())
    return rows

def paragraphs(fold):
    pool = {d: [] for d in DOMAINS}
    for e in json.loads((DATA / "documents.json").read_text()):
        if e["fold"] != fold:
            continue
        raw = (DATA / "upstream" / e["path"]).read_bytes()
        assert digest(raw) == e["sha256"]
        for pi, par in enumerate(re.split(r"\n\s*\n", raw.decode().replace("\r\n", "\n"))):
            text = " ".join(par.lower().split())
            if len(text) < 12 or text.startswith(("..", ":")) or len(set(text)) < 6:
                continue
            pool[e["domain"]].append((e["path"], pi, text))
    return pool

def sample(pool, rng, length=None):
    while True:
        path, pi, s = rng.choice(pool)
        if length is None:
            # Uniform paragraph, then one natural 128-character block (including its tail).
            offset = 128 * rng.randrange((len(s) + 127) // 128)
            n = min(128, len(s) - offset)
            if n < 2:
                continue
        else:
            n = length
            if len(s) < n:
                continue
            offset = rng.randrange(len(s) - n + 1)
        ids = tuple(TABLE.get(c, 0) for c in s[offset:offset+n])
        return (f"{path}#{pi}:{offset}+{n}", ids)

def windows(fold, regime, seed, steps):
    pool = paragraphs(fold)
    rng = random.Random(seed)
    stream = []
    for step in range(1, steps + 1):
        row = []
        for d in DOMAINS:
            quota = WINDOW // len(DOMAINS)
            long_count = 6 if regime == "shift" and step >= SHIFT_AT else 1
            modes = ["long"] * long_count + ["medium"] * 3 + ["short"] * (quota - long_count - 3)
            rng.shuffle(modes)
            for mode in modes:
                n = None if regime == "natural" else rng.randint(*{
                    "short": (12, 28), "medium": (32, 60), "long": (85, 128)}[mode])
                key, ids = sample(pool[d], rng, n)
                row.append((d, key, ids))
        rng.shuffle(row)
        stream.append(row)
    return stream

def identity(window):
    return digest(json.dumps([(d, key, ids) for d, key, ids in window],
                             separators=(",", ":")).encode())
