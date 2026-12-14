"""Trigram language model with Stupid Backoff (Brants et al. 2007).

Built by build_ngrams.py from Leipzig German corpora; stored as sorted
uint64 keys + uint32 counts per order (numpy), plus the word → id vocabulary.
A trigram's key packs three 21-bit word ids, so lookup is one binary search.

Stupid Backoff isn't a normalised probability, but it was designed for
ranking with large counts and that's all we use it for: comparing the
original word and a candidate in the same slot.

    S(w | u v) = c(u v w) / c(u v)        if c(u v w) > 0
               = 0.4 · S(w | v)           otherwise
    S(w | v)   = c(v w) / c(v)  or  0.4 · c(w) / N
"""

from __future__ import annotations

import json
import math
import pathlib
import re

import numpy as np

WORD = re.compile(r"[^\W\d_]+(?:['’][^\W\d_]+)?")
BITS = 21
V = 1 << BITS          # vocabulary cap; ids ≥ V-1 share the <unk> id
UNK = V - 1
BOS, EOS = 0, 1        # <s>, </s>
ALPHA = 0.4


def words(text: str) -> list[str]:
    return [w.lower() for w in WORD.findall(text)]


class NgramModel:
    def __init__(self, vocab: dict[str, int], tables: dict[int, tuple[np.ndarray, np.ndarray]], total: int):
        self.vocab, self.tables, self.total = vocab, tables, total

    @classmethod
    def load(cls, path: pathlib.Path) -> "NgramModel":
        meta = json.loads((path / "meta.json").read_text())
        vocab = json.loads((path / "vocab.json").read_text(encoding="utf-8"))
        tables = {}
        for n in (1, 2, 3):
            tables[n] = (np.load(path / f"keys{n}.npy", mmap_mode="r"),
                         np.load(path / f"counts{n}.npy", mmap_mode="r"))
        return cls(vocab, tables, meta["tokens"])

    def ids(self, ws: list[str]) -> list[int]:
        return [self.vocab.get(w, UNK) for w in ws]

    def count(self, gram: tuple[int, ...]) -> int:
        key = 0
        for i in gram:
            key = (key << BITS) | i
        keys, counts = self.tables[len(gram)]
        j = int(np.searchsorted(keys, key))
        return int(counts[j]) if j < len(keys) and int(keys[j]) == key else 0

    def sb(self, w: int, h1: int, h2: int) -> float:
        """Stupid Backoff score of w after (h1, h2)."""
        c3 = self.count((h1, h2, w))
        if c3:
            return c3 / max(self.count((h1, h2)), 1)
        c2 = self.count((h2, w))
        if c2:
            return ALPHA * c2 / max(self.count((h2,)), 1)
        return ALPHA * ALPHA * max(self.count((w,)), 0.5) / self.total

    def window(self, ws: list[str], start: int, end: int) -> float:
        """Mean log score of positions start..end-1, each given the two before
        it (sentence start padded with <s>)."""
        ids = [BOS, BOS] + self.ids(ws) + [EOS]
        scores = []
        for j in range(start + 2, min(end + 2, len(ids))):
            scores.append(math.log(self.sb(ids[j], ids[j - 2], ids[j - 1])))
        return sum(scores) / len(scores) if scores else 0.0

    def unigram_window(self, ws: list[str], start: int, end: int) -> float:
        ids = [BOS, BOS] + self.ids(ws) + [EOS]
        scores = [math.log(max(self.count((ids[j],)), 0.5) / self.total)
                  for j in range(start + 2, min(end + 2, len(ids)))]
        return sum(scores) / len(scores) if scores else 0.0

    def compare(self, before: list[str], after: list[str], slor: bool = True) -> float | None:
        """How much worse (negative) or better the edited word sequence reads
        than the original, over the changed words plus the two after them.
        None when nothing changed."""
        i = 0
        while i < min(len(before), len(after)) and before[i] == after[i]:
            i += 1
        jb, ja = len(before), len(after)
        while jb > i and ja > i and before[jb - 1] == after[ja - 1]:
            jb, ja = jb - 1, ja - 1
        if i == jb and i == ja:
            return None
        a = self.window(after, i, ja + 2)
        b = self.window(before, i, jb + 2)
        if slor:
            # SLOR (Pauls & Klein 2012; Kann et al. 2018): subtract each word's
            # plain frequency so a common word doesn't win just for being common.
            # What's left is how well the words fit this context.
            a -= self.unigram_window(after, i, ja + 2)
            b -= self.unigram_window(before, i, jb + 2)
        return a - b
