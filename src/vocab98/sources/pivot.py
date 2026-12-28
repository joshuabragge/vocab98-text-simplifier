"""Pivot source: German → English → German, alternatives at t's position.

The sentence is translated to English, then translated back with the words
before t as a target prefix. The model's best continuations after that
prefix are taken as possible words for t; the first full word of each is
mapped to a lemma through the inflection table.
"""

from __future__ import annotations

import re

from vocab98 import roundtrip
from vocab98.pipeline import _family

_N = 32  # alternatives at the pivot position
_MAX_DECODING = 24  # short: only the rest of the sentence is needed
_WORD = re.compile(r"[A-Za-zÄÖÜäöüß][A-Za-zÄÖÜäöüß-]*")


def _pivot() -> roundtrip.CT2Pivot | None:
    """The CTranslate2 models, loaded once per process (None if no data)."""
    root = roundtrip.paths.DATA / "ct2-fp32"
    if not (root / "opus-mt-de-en").is_dir() or not (root / "opus-mt-en-de").is_dir():
        return None
    pt = getattr(roundtrip, "_PIVOT", None)
    if pt is None:
        pt = roundtrip._PIVOT = roundtrip.CT2Pivot(root)
    return pt


def _form_lemmas(res) -> dict[str, list[str]]:
    """form.lower() -> lemmas, in a fixed order (built once per Resources)."""
    idx = getattr(res, "_pivot_form_lemmas", None)
    if idx is None:
        idx = {}
        for key, (form, _n) in res.forms.items():
            lemma = key.split("|", 1)[0]
            lst = idx.setdefault(form.lower(), [])
            if lemma not in lst:
                lst.append(lemma)
        for lst in idx.values():
            lst.sort(key=lambda w: (-res.zipf_lemma(w), w))
        res._pivot_form_lemmas = idx
    return idx


def _lemmas_of(form: str, res, fam: str) -> list[str]:
    """Lemmas of `form` that have the part-of-speech family `fam`."""
    return [lemma for lemma in _form_lemmas(res).get(form.lower(), ())
            if any(_family(tag) == fam and (lemma, tag) in res.by_lemma_tag
                   for tag in ("NN", "VVFIN", "VVINF", "VVPP", "VVIZU", "ADJA", "ADJD", "ADV"))]


def _first_word(tokens: list[str], tok_en) -> str:
    text = tok_en.decode(tok_en.convert_tokens_to_ids(tokens), skip_special_tokens=True)
    m = _WORD.search(text)
    return m.group().strip("-") if m else ""


def _en_sentence(res, text: str, pt) -> str:
    """German sentence → English, cached per Resources by the sentence text."""
    cache = getattr(res, "_pivot_en", None)
    if cache is None:
        cache = res._pivot_en = {}
    if text not in cache:
        cache[text] = pt.translate([text])[0]
    return cache[text]


def pivot(d, t) -> list[str]:
    """German lemmas for t's slot from an English round trip, in hypothesis order."""
    pt = _pivot()
    fam = _family(t.tag)
    if pt is None or fam is None:
        return []
    res = d.res
    sent = d.by_sent[t.sent]
    pos = next((i for i, x in enumerate(sent) if x is t), None)
    if pos is None:
        return []
    en = _en_sentence(res, d.render_sent(t.sent), pt)
    if not en:
        return []

    target_prefix = None
    pr: list[str] = []
    if pos > 0:
        # text_target: the prefix must be target-side tokens
        ids = pt.tok_en(text_target=" ".join(x.text for x in sent[:pos]),
                        add_special_tokens=False).input_ids
        pr = pt.tok_en.convert_ids_to_tokens(ids)
        target_prefix = [pr]
    src = [pt.tok_en.convert_ids_to_tokens(pt.tok_en.encode(en))]
    result = pt.en_de.translate_batch(src, target_prefix=target_prefix, beam_size=4, num_hypotheses=_N,
                                      return_alternatives=target_prefix is not None,
                                      max_decoding_length=_MAX_DECODING)[0] if target_prefix else \
        pt.en_de.translate_batch(src, beam_size=_N, num_hypotheses=_N, max_decoding_length=_MAX_DECODING)[0]

    out: list[str] = []
    for hyp in result.hypotheses:
        rest = hyp[len(pr):] if pr and hyp[: len(pr)] == pr else hyp
        if pr and rest and not rest[0].startswith("▁"):
            continue   # it continues the word before t, it doesn't replace t
        word = _first_word(rest, pt.tok_en) if rest else ""
        if not word:
            continue
        for lemma in _lemmas_of(word, res, fam):
            if lemma == t.key or lemma in out or not d.reader.knows(lemma, lemma):
                continue
            out.append(lemma)
            if len(out) >= 20:
                return out
    return out
