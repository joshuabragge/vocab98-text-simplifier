"""The cheap checks (spec ⑤): translation similarity and grammar.

- Translate original and edit to English (opus-mt-de-en), compare the
  English with chrF and a sentence-embedding cosine. No back-translation.
- LanguageTool (local server, port 8081): the edit may add no new errors.

Everything is cached by text, so re-running a sentence across readers or
parameter sets costs nothing.
"""

from __future__ import annotations

import collections
import difflib
import functools
import re

import requests
import sacrebleu

LT_URL = "http://localhost:8081/v2/check"
# Rules that fire on old spelling or style, not on the edit itself.
LT_IGNORED_CATEGORIES = {"TYPOS", "STYLE", "REDUNDANCY", "COLLOQUIALISMS", "TYPOGRAPHY", "REPETITIONS_STYLE"}


class Translator:
    def __init__(self, model: str = "Helsinki-NLP/opus-mt-de-en"):
        import torch
        from transformers import MarianMTModel, MarianTokenizer

        self.device = "mps" if torch.backends.mps.is_available() else "cpu"
        self.tok = MarianTokenizer.from_pretrained(model)
        self.model = MarianMTModel.from_pretrained(model).to(self.device).eval()
        self.cache: dict[str, str] = {}
        self.calls = 0

    def translate(self, texts: list[str]) -> list[str]:
        import torch

        todo = [t for t in dict.fromkeys(texts) if t not in self.cache]
        for i in range(0, len(todo), 16):
            batch = todo[i:i + 16]
            enc = self.tok(batch, return_tensors="pt", padding=True, truncation=True).to(self.device)
            with torch.no_grad():
                out = self.model.generate(**enc, num_beams=4, max_new_tokens=256)
            for src, ids in zip(batch, out):
                self.cache[src] = self.tok.decode(ids, skip_special_tokens=True)
            self.calls += len(batch)
        return [self.cache[t] for t in texts]


class Embedder:
    def __init__(self, model: str = "sentence-transformers/all-MiniLM-L6-v2"):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model)
        self.cache: dict[str, object] = {}

    def fill(self, texts: list[str]) -> None:
        """Encode whatever isn't cached yet, in one batch."""
        todo = [t for t in dict.fromkeys(texts) if t not in self.cache]
        if todo:
            for t, v in zip(todo, self.model.encode(todo, normalize_embeddings=True, batch_size=64)):
                self.cache[t] = v

    def best_match(self, a: list[str], b: list[str]) -> tuple[float, str, str]:
        """Highest cosine over all (a_i, b_j) pairs: one shared sense is enough."""
        self.fill(a + b)
        best = (-1.0, "", "")
        for x in a:
            for y in b:
                c = float(self.cache[x] @ self.cache[y])
                if c > best[0]:
                    best = (c, x, y)
        return best

    def cosine(self, a: str, b: str) -> float:
        todo = [t for t in (a, b) if t not in self.cache]
        if todo:
            for t, v in zip(todo, self.model.encode(todo, normalize_embeddings=True)):
                self.cache[t] = v
        return float(self.cache[a] @ self.cache[b])


def chrf(reference: str, hypothesis: str) -> float:
    return sacrebleu.sentence_chrf(hypothesis, [reference]).score


@functools.lru_cache(maxsize=100_000)
def grammar_errors(text: str, strict: bool = False) -> tuple[str, ...]:
    """LanguageTool rule ids for `text`. strict=False skips spelling and
    style categories (old spellings in Kafka/Grimm trip them); strict=True
    keeps everything, for comparing a free rewrite with its original, where
    only *new* errors count anyway."""
    import time

    for attempt in range(8):  # the local server can restart mid-run
        try:
            r = requests.post(LT_URL, data={"language": "de-DE", "text": text}, timeout=30)
            r.raise_for_status()
            break
        except requests.RequestException:
            if attempt == 7:
                raise
            time.sleep(5)
    rules = []
    for m in r.json()["matches"]:
        if not strict and m["rule"]["category"]["id"] in LT_IGNORED_CATEGORIES:
            continue
        rules.append(m["rule"]["id"])
    return tuple(sorted(rules))


def new_grammar_errors(before: str, after: str, strict: bool = False) -> list[str]:
    diff = collections.Counter(grammar_errors(after, strict)) - collections.Counter(grammar_errors(before, strict))
    return sorted(diff.elements())


def german_sanity(res, before: str, after: str, min_zipf: float = 2.5) -> list[str]:
    """Deterministic checks on the German itself (machine translation
    repairs broken German, so the meaning check can't see these):
    - a word repeated back to back that wasn't in the original
      ("Millionen Millionen", "wurde wurde");
    - a new word that German doesn't attest: not in the frequency pack,
      not a lemma or general-German word with Zipf ≥ min_zipf, and not a
      compound of attested parts ("Companies", "Aktionare")."""
    issues = []
    wb = re.findall(r"\w+(?:-\w+)*", before)
    wa = re.findall(r"\w+(?:-\w+)*", after)
    reps_b = {(x.lower(), y.lower()) for x, y in zip(wb, wb[1:]) if x.lower() == y.lower()}
    for x, y in zip(wa, wa[1:]):
        if x.lower() == y.lower() and (x.lower(), y.lower()) not in reps_b:
            issues.append(f"repeated word: {x} {y}")
    for phrase in re.findall(r"(\b\w+-\s+und\s+)(?=\1)", after):
        issues.append(f"repeated phrase: {phrase.strip()}")
    old = {w.lower() for w in wb}
    for w in wa:
        lw = w.lower()
        if lw in old or any(c.isdigit() for c in w) or w.isupper():
            continue
        if lw in res.pack or res.zipf_general(lw) >= min_zipf or res.lemma_zipf.get(w, 0) >= min_zipf:
            continue
        if w[:1].isupper() and any(res.compound_head(v, lambda h: True)
                                   for v in [w] + [w[: -len(e)] for e in ("es", "s", "en", "n", "e", "er", "ern")
                                                   if w.endswith(e) and len(w) - len(e) >= 6]):
            continue  # a compound of attested parts, any case ending (Eisenbahnnetzes)
        issues.append(f"unattested word: {w}")
    issues += _reinflected_compounds(res, wb, wa)
    return issues


_NOUN_FORMS: dict | None = None


def _noun_forms(res) -> dict[str, set[str]]:
    """lowercased noun form → the lemmas it is a form of (morph table)."""
    global _NOUN_FORMS
    if _NOUN_FORMS is None:
        _NOUN_FORMS = {}
        for (lemma, tag), feats in res.by_lemma_tag.items():
            if tag == "NN":
                for form, _ in feats.values():
                    _NOUN_FORMS.setdefault(form.lower(), set()).add(lemma)
    return _NOUN_FORMS


def _fold(word: str) -> str:
    return word.lower().replace("ä", "a").replace("ö", "o").replace("ü", "u")


def _common_prefix(a: str, b: str) -> str:
    n = 0
    while n < min(len(a), len(b)) and a[n] == b[n]:
        n += 1
    return a[:n]


def _splits(forms: dict, a: str, b: str) -> list[tuple[set[str], set[str]]]:
    """Every point where `a` and `b` share the front (3+ letters) and both
    endings are known noun forms of one stem, differing only in the last
    letters (rates/rate, not nahverkehr/fernverkehr): their lemmas."""
    la, lb = a.lower(), b.lower()
    out = []
    for i in range(3, min(len(la), len(lb)) - 2):
        if la[:i] != lb[:i]:
            break
        ta, tb = la[i:], lb[i:]
        stem = len(_common_prefix(ta, tb))
        if ta in forms and tb in forms and stem >= max(3, min(len(ta), len(tb)) - 2):
            out.append(({_fold(x) for x in forms[la[i:]]}, {_fold(x) for x in forms[lb[i:]]}))
    return out


def _reinflected_compounds(res, words_before: list[str], words_after: list[str]) -> list[str]:
    """A compound from the original, re-inflected so its ending became a
    *different* noun: Gesamtbetriebsrates → Gesamtbetriebsrate (Rates is
    Rat, Rate is the fee). Flagged only if at every point where the two
    share their front, the endings belong to different nouns; umlauts are
    folded (Betriebsrat → Betriebsräte passes). §29."""
    forms = _noun_forms(res)
    old = {w.lower() for w in words_before}
    issues = []
    for o in dict.fromkeys(w for w in words_before if w[:1].isupper() and len(w) >= 8):
        for w in words_after:
            if w.lower() in old or not w[:1].isupper() or w.lower() == o.lower():
                continue
            splits = _splits(forms, o, w)
            if splits and all(not (x & y) for x, y in splits):
                issues.append(f"re-inflected compound: {o} → {w}")
    return issues


def changed_chunks(en_before: str, en_after: str) -> list[tuple[str, str]]:
    """Each separate run of changed English words, as (removed, added)."""
    wb = re.findall(r"\w+", en_before.lower())
    wa = re.findall(r"\w+", en_after.lower())
    out = []
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, wb, wa, autojunk=False).get_opcodes():
        if op != "equal":
            out.append((" ".join(wb[i1:i2]), " ".join(wa[j1:j2])))
    return out


def changed_spans(en_before: str, en_after: str) -> tuple[str, str]:
    """The English words removed and added by the edit (word-level diff)."""
    wb = re.findall(r"\w+", en_before.lower())
    wa = re.findall(r"\w+", en_after.lower())
    rem, add = [], []
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, wb, wa, autojunk=False).get_opcodes():
        if op != "equal":
            rem += wb[i1:i2]
            add += wa[j1:j2]
    return " ".join(rem), " ".join(add)


class Checker:
    def __init__(self):
        self.mt = Translator()
        self.emb = Embedder()

    def meaning(self, before: list[str], after: list[str]) -> list[tuple[float, float]]:
        """(chrF, cosine) of the English of each before/after pair."""
        en = self.mt.translate(before + after)
        eb, ea = en[:len(before)], en[len(before):]
        return [(chrf(b, a), self.emb.cosine(b, a)) for b, a in zip(eb, ea)]

    def span(self, en_before: str, en_after: str) -> tuple[str, str, float]:
        """Cosine of only the English words that changed.

        Sentence-level scores dilute a one-word swap: "were covered" →
        "were abandoned" in a 30-word sentence still scored chrF 77 / cos 0.93.
        Identical English → 1.0. One side empty → 0.0 (the edit added or lost
        meaning the other side doesn't have).
        """
        rem, add = changed_spans(en_before, en_after)
        if not rem and not add:
            return rem, add, 1.0
        if not rem or not add:
            return rem, add, 0.0
        return rem, add, self.emb.cosine(rem, add)

    def span_near(self, en_before: str, en_after: str, orig_stems: set[str],
                  fixed_stem: bool = False, fillers: frozenset[str] = frozenset()) -> tuple[str, str, float]:
        """Like span(), but only the chunk that holds the edited word.

        The translator often rewords other parts of the sentence too, which
        inflated bestreiten → bezahlen to 0.55. The chunk whose removed words
        include a dictionary gloss of the original word is the one that
        matters; without one, the worst chunk decides (conservative).
        """
        from vocab98.resources import en_stem

        chunks = changed_chunks(en_before, en_after)
        # a chunk that only adds or removes a filler says nothing about the swapped word
        chunks = [(r, a) for r, a in chunks
                  if not ((not r or not a) and set((r or a).split()) <= fillers)]
        if not chunks:
            return "", "", 1.0
        def cos(rem: str, add: str) -> float:
            if not rem or not add:
                return 0.0
            return self.emb.cosine(rem, add)
        for rem, add in chunks:
            if {en_stem(w, fixed_stem) for w in rem.split()} & orig_stems:
                return rem, add, cos(rem, add)
        scored = [(cos(r, a), r, a) for r, a in chunks]
        c, r, a = min(scored)
        return r, a, c

    def english(self, text: str) -> str:
        return self.mt.translate([text])[0]
