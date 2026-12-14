"""Cognates: German words an English reader recognises without having
learned them (Infrastruktur, Konflikt, spinnen), counted as known so they
are never replaced (§14, §25).

A word is a cognate *candidate* if one of its dictionary (WikDict) English
translations is spelled alike:

- "raw" (§14): difflib ratio of the two spellings ≥ min_ratio, words of 5+
  letters. Misses spelling conventions: Konflikt/conflict 0.75,
  Fotografie/photography 0.57.
- "normalised" (default): both spellings are first mapped onto a shared
  skeleton (umlauts and ß, sch→sh, ph→f, th→t, k/z/c/q→k, y→i, doubled
  letters, final e) and German endings onto English ones (-ität→-ity,
  -ie→-y, -ik→-ic(s), -isch→-ic(al), -ell→-al, -ur→-ure, -ismus→-ism,
  -ieren→-ate/-ize/-e/""). Words under 5 letters must match exactly after
  normalising (Film, Logo, Bus). Capitalised glosses are skipped: they are
  proper nouns or untranslated entries (Wende → "Wend", the Slavic people).

A candidate is *confirmed in context* (cognate_context, default on) only if
the machine translation of its sentence uses that English word. One spelling
can hide two meanings; the translation shows which one the sentence uses:
"EEG-Novelle" → "amendment", not "novella"; "Konzern" → "group", not
"concern"; "Rad" (spinning wheel) → "wheel", not "rad".

The translator is opus-mt de→en: the CTranslate2 float32 conversion in
data/ct2-fp32 if present (fast), else the PyTorch model; both give the
same output. (Not int8: its output depends on which sentences share a
batch, §23, so a word's verdict could change with the text around it.) Translations are cached
in memory and on disk (data/cache/), so re-running a text costs nothing.
"""

from __future__ import annotations

import difflib
import re
import sqlite3

from vocab98 import paths

DE_ENDINGS = (
    ("ität", ("ity",)), ("tät", ("ty",)), ("ie", ("y",)), ("ik", ("ic", "ics")),
    ("isch", ("ic", "ical")), ("ell", ("al",)), ("ur", ("ure",)), ("ismus", ("ism",)),
    ("ieren", ("ate", "ize", "ise", "e", "")), ("ern", ("er",)), ("en", ("",)),
)
# English endings a confirmed cognate may carry in the translation
# (richer, westward, drones, conflicting).
EN_ENDINGS = ("s", "es", "er", "ers", "est", "ed", "d", "ing", "ings", "ly", "ward", "wards",
              "ic", "ical", "al", "ist", "ists", "y", "ation", "ations")


def skeleton(word: str) -> str:
    w = word.lower().replace("ß", "ss").replace("ä", "a").replace("ö", "o").replace("ü", "u")
    w = w.replace("sch", "sh").replace("ph", "f").replace("th", "t")
    w = re.sub(r"[kzq]|c(?!h)", "k", w).replace("y", "i")
    w = re.sub(r"(.)\1", r"\1", w)
    return w.rstrip("e")


def _german_variants(lemma: str) -> set[str]:
    low = lemma.lower()
    out = {low}
    for de, ens in DE_ENDINGS:
        if low.endswith(de) and len(low) > len(de) + 2:
            out.update(low[: -len(de)] + en for en in ens)
    return out


def _ratio(a: str, b: str) -> float:
    return difflib.SequenceMatcher(None, a, b).ratio()


def matching_glosses(glosses: list[str], lemma: str, mode: str = "normalised",
                     min_ratio: float = 0.8, min_len: int = 3) -> list[str]:
    """The single-word English glosses spelled like `lemma` (see module doc)."""
    low = lemma.lower()
    if mode == "raw":
        if len(low) < 5:
            return []
        return [g.lower().strip() for g in glosses
                if " " not in g.strip() and _ratio(low, g.lower().strip()) >= min_ratio]
    if len(low) < min_len:
        return []
    variants = {skeleton(v) for v in _german_variants(lemma)}
    out = []
    for g in glosses:
        g = g.strip()
        if not g.isalpha() or g[:1].isupper():
            continue
        g = g.lower()
        forms = {skeleton(g)} | ({skeleton(g[:-1])} if g.endswith("s") and len(g) > 4 else set())
        if len(low) < 5:
            ok = bool(variants & forms)
        else:
            ok = any(_ratio(v, f) >= min_ratio for v in variants for f in forms)
        if ok and g not in out:
            out.append(g)
    return out


def used_in(english: str, glosses: list[str]) -> bool:
    """Does the English sentence use one of the glosses (any inflection)?"""
    from vocab98.resources import en_stem

    low = english.lower()
    words = re.findall(r"[a-z]+", low) + [w.replace("-", "") for w in re.findall(r"[a-z]+(?:-[a-z]+)+", low)]
    stems = {en_stem(w) for w in words}
    skels = [skeleton(w) for w in words]
    stem_skels = {skeleton(en_stem(w)) for w in words}
    for g in glosses:
        if g in words or en_stem(g) in stems or skeleton(en_stem(g)) in stem_skels:
            return True
        sg = skeleton(g)
        if len(sg) >= 4 and any(s.startswith(sg) and s[len(sg):] in EN_ENDINGS for s in skels):
            return True   # rich ~ richer, west ~ westward, drone ~ drones
        if len(sg) >= 5 and any(s.startswith(sg[: len(sg) - 2]) for s in skels):
            return True   # conflict ~ conflicting, photograph ~ photography
    return False


class _Translator:
    """German → English, cached in memory and in data/cache/<name>.sqlite."""

    def __init__(self):
        ct2 = paths.DATA / "ct2-fp32" / "opus-mt-de-en"
        if ct2.exists():
            from vocab98.roundtrip import CT2Pivot
            self._mt, self.name = CT2Pivot(), "opus-mt-de-en-ct2-fp32"
            self._fn = self._mt.translate
        else:
            from vocab98.checks import Translator
            self._mt, self.name = Translator(), "opus-mt-de-en"
            self._fn = self._mt.translate
        self.mem: dict[str, str] = {}
        self.db = None
        try:
            (paths.DATA / "cache").mkdir(parents=True, exist_ok=True)
            self.db = sqlite3.connect(str(paths.DATA / "cache" / f"{self.name}.sqlite"), check_same_thread=False)
            self.db.execute("CREATE TABLE IF NOT EXISTS mt (de TEXT PRIMARY KEY, en TEXT)")
        except sqlite3.Error:
            self.db = None
        self.calls = 0

    def __call__(self, texts: list[str]) -> list[str]:
        todo = [t for t in dict.fromkeys(texts) if t not in self.mem]
        if todo and self.db is not None:
            for i in range(0, len(todo), 500):
                chunk = todo[i:i + 500]
                q = f"SELECT de, en FROM mt WHERE de IN ({','.join('?' * len(chunk))})"
                self.mem.update(dict(self.db.execute(q, chunk).fetchall()))
            todo = [t for t in todo if t not in self.mem]
        if todo:
            out = self._fn(todo)
            self.calls += len(todo)
            self.mem.update(zip(todo, out))
            if self.db is not None:
                self.db.executemany("INSERT OR REPLACE INTO mt VALUES (?, ?)", list(zip(todo, out)))
                self.db.commit()
        return [self.mem[t] for t in texts]


_TRANSLATOR: _Translator | None = None


def translate(texts: list[str]) -> list[str]:
    global _TRANSLATOR
    if _TRANSLATOR is None:
        _TRANSLATOR = _Translator()
    return _TRANSLATOR(texts)


def translator_name() -> str | None:
    return _TRANSLATOR.name if _TRANSLATOR else None
