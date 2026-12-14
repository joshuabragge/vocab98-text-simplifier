"""Readers: who knows which words.

A reader knows a token if its lemma (or the separable-verb unit) is in
`known_lemmas`, or its lowercased surface form is in `known_forms`. That's
the 0/1 `known()` of the spec (D8); the comprehension formula replaces it
later.

Simulated readers sample lemma knowledge from the ability model the
comprehension formula uses, P(known | z) = σ(a · (z − θ)), with θ solved so
the expected number of known lemmas hits a size per CEFR level. The sizes
are invented calibrations, loosely after Milton (2010)'s CEFR vocabulary
bands; the slope is invented too.
"""

from __future__ import annotations

import json
import math
import pathlib
import random
from dataclasses import dataclass, field

from vocab98 import paths

LEVEL_SIZES = {"A2": 2000, "B1": 3500, "B2": 6000}  # [invented]
SLOPE = 6.0  # [invented]: at 2.0 a B1 reader missed über, gut, gehen; 6.0 knows the top 500


@dataclass
class Reader:
    """Lemmas and forms are stored lowercased: LingQ terms are lowercase,
    spaCy capitalises noun lemmas."""

    name: str
    known_lemmas: set[str] = field(default_factory=set)
    known_forms: set[str] = field(default_factory=set)
    learning_lemmas: set[str] = field(default_factory=set)
    learning_forms: set[str] = field(default_factory=set)
    # every saved word under the known cut-off (LingQ 1 up to the cut-off):
    # words the reader is already working on
    progress_lemmas: set[str] = field(default_factory=set)
    progress_forms: set[str] = field(default_factory=set)
    theta: float | None = None

    def __post_init__(self):
        for name in ("known_lemmas", "known_forms", "learning_lemmas", "learning_forms",
                     "progress_lemmas", "progress_forms"):
            setattr(self, name, {w.lower() for w in getattr(self, name)})

    def knows(self, key: str, form: str | None = None) -> bool:
        if key.lower() in self.known_lemmas:
            return True
        return form is not None and form.lower() in self.known_forms

    def in_progress(self, key: str, form: str | None = None) -> bool:
        """Saved in LingQ at any level under the known cut-off."""
        if key.lower() in self.progress_lemmas:
            return True
        return form is not None and form.lower() in self.progress_forms

    def is_learning(self, key: str, form: str | None = None) -> bool:
        """Saved in LingQ below the known cut-off (levels 3–4 by default)."""
        if key.lower() in self.learning_lemmas:
            return True
        return form is not None and form.lower() in self.learning_forms


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


def solve_theta(zipfs: list[float], size: float, slope: float = SLOPE) -> float:
    lo, hi = 0.0, 9.0
    for _ in range(60):
        mid = (lo + hi) / 2
        expected = sum(_sigmoid(slope * (z - mid)) for z in zipfs)
        if expected > size:
            lo = mid  # too many known: raise the bar
        else:
            hi = mid
    return (lo + hi) / 2


def simulate(lemma_zipf: dict[str, float], level: str, seed: int = 0,
             slope: float = SLOPE) -> Reader:
    items = sorted(lemma_zipf.items())
    theta = solve_theta([z for _, z in items], LEVEL_SIZES[level], slope)
    rng = random.Random(f"{level}-{seed}")
    known = {lemma for lemma, z in items if rng.random() < _sigmoid(slope * (z - theta))}
    return Reader(name=f"sim-{level}", known_lemmas=known, theta=theta)


# Lichtung export statuses (LingQKit VocabWordStatus) as LingQ levels 1–5.
# Ignored counts as known: the reader told LingQ not to track it.
EXPORT_LEVELS = {"learning-1": 1, "learning-2": 2, "learning-3": 3, "level4": 4,
                 "known": 5, "ignored": 5}


def from_lichtung_export(path: pathlib.Path, min_level: int = 5, learning_min: int = 3,
                         lemmatize=None) -> Reader:
    """Lichtung's "Export German Vocabulary as JSON" (Settings → Languages).

    A word is known at `min_level` and above (5 = Known only, 4 = level 4
    and Known, 3 = level 3 and up). Levels from `learning_min` up to the
    cut-off are "learning": not known, but preferred as synonyms.

    The export holds surface forms (LingQ terms). With `lemmatize`
    (form → lemma), each known form also marks its lemma known, so knowing
    "ging" counts "gehen" too. That's an assumption to measure, not a fact
    about the reader.
    """
    data = json.loads(path.read_text(encoding="utf-8"))
    known, learning, progress = set(), set(), set()
    for e in data["words"]:
        term = (e.get("term") or "").strip().lower()
        level = EXPORT_LEVELS.get(e.get("status", ""))
        if not term or level is None:
            continue
        if level >= min_level:
            known.add(term)
        else:
            progress.add(term)
            if level >= learning_min:
                learning.add(term)
    r = Reader(name=f"export-L{min_level}", known_forms=known, learning_forms=learning,
               progress_forms=progress)
    if lemmatize is not None:
        r.known_lemmas = {lemma.lower() for lemma in lemmatize(sorted(known))}
        r.learning_lemmas = {lemma.lower() for lemma in lemmatize(sorted(learning))} - r.known_lemmas
        r.progress_lemmas = {lemma.lower() for lemma in lemmatize(sorted(progress))} - r.known_lemmas
        r.name += "-lemma"
    return r


def from_word_list(path: pathlib.Path, lemmatize=None) -> Reader:
    """A plain text file, one known word per line (blank lines and lines
    starting with # are skipped). Any vocabulary source works: an Anki
    deck's fronts, a LingQ CSV's first column, a hand-written list. With
    `lemmatize`, each word also marks its lemma known, as for exports."""
    words = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        w = line.strip().lower()
        if w and not w.startswith("#"):
            words.add(w)
    r = Reader(name="list", known_forms=words)
    if lemmatize is not None:
        r.known_lemmas = {lemma.lower() for lemma in lemmatize(sorted(words))}
        r.name += "-lemma"
    return r


def _lemmatizer(res):
    def lemmatize(forms):
        nlp = res.nlp
        with nlp.select_pipes(enable=["tok2vec", "tagger", "morphologizer", "lemmatizer",
                                      "attribute_ruler"]):
            return [res.modern(doc[0].lemma_) if len(doc) else f for f, doc in zip(forms, nlp.pipe(forms))]
    return lemmatize


def export_reader(res, path: pathlib.Path, level: int, lemmas: bool = True) -> Reader:
    """A Lichtung vocabulary export as a reader, with known forms also
    marking their lemma known (used by load() and test_regression.py)."""
    return from_lichtung_export(path, min_level=level, lemmatize=_lemmatizer(res) if lemmas else None)


READER_HELP = ("who reads: a Lichtung export (.json), a word list (.txt, one known word per line), "
               "or A2 / B1 / B2 for a simulated reader. Default: data/de.json if present, else B1")


def load(res, spec: str | None = None, level: int = 3, lemmas: bool = True) -> Reader:
    """The --reader option of every script (READER_HELP). `level` is the
    LingQ level counted known for exports. `res` gives the lemmatizer and,
    for simulated readers, the lemma frequencies."""
    if spec is None:
        spec = str(paths.DATA / "de.json") if (paths.DATA / "de.json").exists() else "B1"
    if spec in LEVEL_SIZES:
        return simulate(res.lemma_zipf, spec)
    path = pathlib.Path(spec)
    if path.suffix == ".json":
        return export_reader(res, path, level, lemmas)
    return from_word_list(path, lemmatize=_lemmatizer(res) if lemmas else None)
