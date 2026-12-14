"""Lexical anchoring for free paraphrases (spec §23).

A paraphrase from round-trip translation can swap a word for the wrong
sense of a shared English word (Kapital → "capital" → Hauptstadt) or a
near-neighbour (Personennahverkehr → Personenfernverkehr), and checks that
read English share that blind spot. So every content word a paraphrase
*adds* must be anchored to a content word it *removed* by a German
relation, independent of any translation:

- the same lemma (an inflection change), or a word-family relative;
- an OpenThesaurus synonym (synsets keep senses apart: Kapital and
  Hauptstadt are not in one);
- a compound relation (the added word is a head or part of the removed
  one, or the reverse: Schienennetz → Netz);
- at least two shared WikDict translations (one shared gloss is how
  Kapital/Hauptstadt meet).

Only nouns need an anchor (calibrated on the 23 sentences round trip
accepted on Deutsche Bahn, §23): verbs and adjectives paraphrase freely
(bezuschussen → unterstützen, belaufen → betragen) and are left to the
meaning check through an independent translator. Common nouns (Zipf ≥ 5:
Jahr, Teil, Mitglied, Zahl) are paraphrase scaffolding and need none.
Two compounds on the same head (Fernlinie ~ Langstreckenlinie) count as
related.
"""

from __future__ import annotations

import collections

CONTENT = {"NOUN", "VERB", "ADJ", "ADV"}
# Compound modifiers that contrast: two compounds on one head are *not*
# related when their modifiers are one of these pairs (Personennahverkehr ≠
# Personenfernverkehr, Ostteil ≠ Westteil), §29.
CONTRASTS = [("nah", "fern"), ("ost", "west"), ("nord", "süd"), ("inland", "ausland"), ("import", "export"),
             ("innen", "außen"), ("personen", "güter"), ("stadt", "land"), ("haupt", "neben"),
             ("ober", "unter"), ("früh", "spät"), ("klein", "groß"), ("hoch", "tief"), ("kurz", "lang"),
             ("alt", "neu"), ("einfuhr", "ausfuhr"), ("ankunft", "abfahrt"), ("eingang", "ausgang"),
             ("mindest", "höchst"), ("privat", "staats"), ("bundes", "landes")]


def _contrast(a: str, b: str) -> bool:
    return any((x in a and y in b and y not in a and x not in b) or (y in a and x in b and x not in a and y not in b)
               for x, y in CONTRASTS)


def _content_lemmas(res, text: str) -> tuple[dict[str, tuple[str, str]], collections.Counter]:
    """lowercased lemma → (lemma, POS), and how often each occurs;
    nominalised adjectives (Reisende) also give their noun form (Reisender)."""
    out, counts = {}, collections.Counter()
    for t in res.nlp(text):
        # a common noun spaCy tagged as a name, even inside an organisation
        # entity ("DB Regio (Personenfernverkehr)"): a dictionary word or a
        # compound of dictionary words
        noun_as_name = (t.pos_ == "PROPN" and t.is_alpha and len(t.text) >= 6
                        and (res.is_attested(t.text) or res.compound_heads_all(t.text)))
        if (t.pos_ in CONTENT or noun_as_name) and t.is_alpha:
            lemma = res.repair_lemma(res.modern(t.lemma_), t.text)
            if not res.is_attested(lemma) and not res.compound_heads_all(lemma) and t.text[:1].isupper():
                # truncated compound lemma (Langstreckenlini): the first form, ending
                # stripped or not, that German attests or that splits into a known
                # compound (Verkehrsabkommen, Zugunternehmen: gold set ap-14, ap-20)
                forms = [t.text[: len(t.text) - len(e)] if e else t.text for e in ("en", "n", "e", "s", "")
                         if t.text.endswith(e)]
                lemma = next((f for f in forms if res.is_attested(f)), None) or next(
                    (f for f in reversed(forms) if res.compound_heads_all(f)), None) or (
                    t.text[:-1] if t.text.endswith("n") else t.text)
            out.setdefault(lemma.lower(), (lemma, "NOUN" if noun_as_name else t.pos_))
            counts[lemma.lower()] += 1
            low = lemma.lower()
            if t.text[:1].isupper() and (low.endswith("end") or low.endswith("ende")):
                noun = (lemma[:1].upper() + lemma[1:]).rstrip("e") + "er"   # Reisende/reisend → Reisender
                out.setdefault(noun.lower(), (noun, "NOUN"))
                counts[noun.lower()] += 1
    return out, counts


def _related(res, a: str, r: str) -> bool:
    al, rl = a.lower(), r.lower()
    if al == rl:
        return True
    if any(s.word == a for s in res.synonyms(r)) or any(s.word == r for s in res.synonyms(a)):
        return True
    if al in rl or rl in al:   # compound part or head (Schienennetz ~ Netz), derivation
        return min(len(al), len(rl)) >= 4
    ha, hr = set(res.compound_heads_all(a)), set(res.compound_heads_all(r))
    if a in hr or r in ha:   # a part of the other
        return True
    if ha & hr:   # the same head, unless the modifiers contrast (nah/fern)
        return not _contrast(al, rl)
    for x in ha:   # the same modifier, synonymous heads (Verkehrsvertrag ~ Verkehrsabkommen)
        for y in hr:
            if al[: len(al) - len(x)] == rl[: len(rl) - len(y)] and (
                    any(sy.word == x for sy in res.synonyms(y)) or any(sy.word == y for sy in res.synonyms(x))):
                return True
    if res.family_base(a, lambda w: w.lower() == rl) or res.family_base(r, lambda w: w.lower() == al):
        return True
    shared = res.gloss_stems(a) & res.gloss_stems(r)
    return len(shared) >= 2


def unanchored(res, original: str, candidate: str, common_zipf: float = 5.0) -> list[str]:
    """Nouns the candidate adds that no removed content word anchors.

    By occurrence, not presence (§29): "DB Fernverkehr (Personenfernverkehr),
    DB Regio (Personennahverkehr)" → "… (Personenfernverkehr), … (Personenfernverkehr)"
    adds no new noun, but one more *Personenfernverkehr* and one fewer
    *Personennahverkehr*, and the two aren't related."""
    (before, n_before), (after, n_after) = _content_lemmas(res, original), _content_lemmas(res, candidate)
    removed = [before[k][0] for k in before if n_after[k] < n_before[k]]
    out = []
    for k, (w, pos) in after.items():
        if n_after[k] <= n_before[k] or pos != "NOUN" or res.zipf_lemma(w) >= common_zipf:
            continue
        if k in before and not any(n_after[r.lower()] < n_before[r.lower()] for r in removed if r.lower() != k):
            continue  # one more of a word already there, nothing removed: repetition, not substitution
        if not any(_related(res, w, r) for r in removed):
            out.append(w)
    return out
