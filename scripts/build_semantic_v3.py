"""Build data/vocab/semantic_v3.json: semantic_v2 in its order, then chord tokens, then the chord training indices' tokens.

    python scripts/build_semantic_v3.py [--check]
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from omr.data.vocab import chord_tokens  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
V2 = os.path.join(REPO, "data", "vocab", "semantic_v2.json")
V3 = os.path.join(REPO, "data", "vocab", "semantic_v3.json")
TRAIN_INDICES = [os.path.join(REPO, "data", "page_crops_chords_v9", "index.json"),
                 os.path.join(REPO, "data", "page_crops_chords_v9_corpus", "index.json")]


def training_extension(base: list, indices=None) -> list:
    """The tokens of the chord training indices that ``base`` lacks, sorted (empty when the indices are absent)."""
    have, extra = set(base), set()
    for path in (TRAIN_INDICES if indices is None else indices):
        if not os.path.exists(path):
            continue
        with open(path, encoding="utf-8") as f:
            for e in json.load(f):
                extra.update(t for t in e["semantic"] if t not in have)
    return sorted(extra)


def v3_tokens(v2_path: str = V2, indices=None) -> list:
    with open(v2_path, encoding="utf-8") as f:
        v2 = json.load(f)
    base = list(v2) + chord_tokens(v2)
    return base + training_extension(base, indices)


def dump(tokens) -> bytes:
    """The layout of the vocab files (``Vocab.save``: one token per line; CRLF like the repository's files)."""
    return ("[\r\n" + ",\r\n".join(json.dumps(t, ensure_ascii=False) for t in tokens) + "\r\n]").encode("utf-8")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="compare the file on disk with the rule instead of writing it")
    args = ap.parse_args(argv)
    toks = v3_tokens()
    data = dump(toks)
    if args.check:
        on_disk = open(V3, "rb").read() if os.path.exists(V3) else b""
        same = on_disk == data
        print(f"{V3}: {'matches the rule' if same else 'DIFFERS from the rule'} ({len(toks)} tokens)")
        return 0 if same else 1
    with open(V3, "wb") as f:
        f.write(data)
    print(f"wrote {V3}: {len(toks)} tokens ({sum(t.startswith('chord-') for t in toks)} chord tokens)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
