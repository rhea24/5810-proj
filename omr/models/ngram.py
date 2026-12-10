"""Token n-gram language model (Witten-Bell interpolation) for CTC shallow fusion."""
from __future__ import annotations

import json
import math
from collections import defaultdict
from typing import Dict, Iterable, List, Sequence, Tuple

BOS, EOS = -1, -2


class TokenNGram:
    def __init__(self, order: int = 3):
        self.order = order
        self.counts: List[Dict[Tuple[int, ...], Dict[int, int]]] = [defaultdict(lambda: defaultdict(int)) for _ in range(order)]
        self.vocab_size = 1
        self._cache: Dict[Tuple[Tuple[int, ...], int], float] = {}

    def fit(self, sequences: Iterable[Sequence[int]], vocab_size: int) -> "TokenNGram":
        self.vocab_size = max(2, vocab_size + 1)
        for seq in sequences:
            toks = [BOS] * (self.order - 1) + list(seq) + [EOS]
            for i in range(self.order - 1, len(toks)):
                w = toks[i]
                for n in range(self.order):
                    h = tuple(toks[i - n:i]) if n > 0 else ()
                    self.counts[n][h][w] += 1
        self._totals = [{h: sum(ws.values()) for h, ws in level.items()} for level in self.counts]
        self._types = [{h: len(ws) for h, ws in level.items()} for level in self.counts]
        self._cache.clear()
        return self

    def prob(self, history: Sequence[int], w: int) -> float:
        h_full = tuple(history[-(self.order - 1):]) if self.order > 1 else ()
        key = (h_full, w)
        if key in self._cache:
            return self._cache[key]
        p = 1.0 / self.vocab_size
        for n in range(0, self.order):
            h = h_full[len(h_full) - n:] if n > 0 else ()
            if n > len(h_full):
                break
            ws = self.counts[n].get(h)
            if not ws:
                continue
            total, types = self._totals[n][h], self._types[n][h]
            lam = total / (total + types)
            p = lam * ws.get(w, 0) / total + (1 - lam) * p
        if len(self._cache) < 2_000_000:
            self._cache[key] = p
        return p

    def logprob(self, history: Sequence[int], w: int) -> float:
        return math.log(max(self.prob(history, w), 1e-12))

    def sequence_logprob(self, seq: Sequence[int]) -> float:
        hist = [BOS] * (self.order - 1)
        lp = 0.0
        for w in list(seq) + [EOS]:
            lp += self.logprob(hist, w)
            hist = hist[1:] + [w] if self.order > 1 else []
        return lp

    def save(self, path: str) -> None:
        data = {"order": self.order, "vocab_size": self.vocab_size,
                "counts": [[[list(h), [[w, c] for w, c in ws.items()]] for h, ws in level.items()] for level in self.counts]}
        with open(path, "w") as f:
            json.dump(data, f)

    @classmethod
    def load(cls, path: str) -> "TokenNGram":
        with open(path) as f:
            data = json.load(f)
        lm = cls(order=data["order"])
        lm.vocab_size = data["vocab_size"]
        for n, level in enumerate(data["counts"]):
            for h, ws in level:
                d = lm.counts[n][tuple(h)]
                for w, c in ws:
                    d[int(w)] = int(c)
        lm._totals = [{h: sum(ws.values()) for h, ws in level.items()} for level in lm.counts]
        lm._types = [{h: len(ws) for h, ws in level.items()} for level in lm.counts]
        return lm
