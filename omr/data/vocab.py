"""Token vocabularies for CTC recognizers."""
from __future__ import annotations

import json
from typing import Iterable, List, Sequence


class Vocab:
    BLANK = 0

    def __init__(self, tokens: Sequence[str]):
        self.itos: List[str] = ["<blank>"] + list(tokens)
        self.stoi = {t: i for i, t in enumerate(self.itos)}

    def __len__(self) -> int:
        return len(self.itos)

    def __contains__(self, token: str) -> bool:
        return token in self.stoi

    def encode(self, tokens: Iterable[str]) -> List[int]:
        return [self.stoi[t] for t in tokens]

    def decode(self, ids: Iterable[int]) -> List[str]:
        return [self.itos[i] for i in ids if i != self.BLANK]

    def save(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.itos[1:], f, indent=0, ensure_ascii=False)

    @classmethod
    def load(cls, path: str) -> "Vocab":
        with open(path, "r", encoding="utf-8") as f:
            return cls(json.load(f))

    @classmethod
    def build(cls, sequences: Iterable[Sequence[str]], extra: Sequence[str] = ()) -> "Vocab":
        tokens = set(extra)
        for seq in sequences:
            tokens.update(seq)
        return cls(sorted(tokens))


def chord_tokens(tokens: Sequence[str]) -> List[str]:
    pitches = set()
    for t in tokens:
        if t.startswith("note-"):
            pitches.add(t[len("note-"):].split("_", 1)[0])
    return [f"chord-{p}" for p in sorted(pitches)]
