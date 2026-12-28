"""Candidates from resources already on disk (statistics plan WP2).

odenet: synset members. invdict: WikDict inverted over shared English
glosses. morph: synonyms of a word-family relative. compound: the same
compound with a synonym in one part.
"""

from __future__ import annotations

import collections
import re
import xml.etree.ElementTree as ET

from vocab98 import paths
from vocab98.resources import en_stem

LIMIT = 20
EMPTY_GLOSS_WORDS = {"to", "sth", "sb", "the", "a", "an", "one", "oneself", "someone", "something"}


def _ranked(d, words) -> list[str]:
    """Reader-known only, unique, in the order given."""
    out = []
    for w in words:
        if w not in out and " " not in w and d.reader.knows(w, w):
            out.append(w)
    return out[:LIMIT]


def _odenet(res) -> tuple[dict, dict]:
    """lemma → synsets and synset → lemmas, all parts of speech."""
    if not hasattr(res, "_odenet_all"):
        synsets, members = collections.defaultdict(list), collections.defaultdict(list)
        for _, el in ET.iterparse(paths.DATA / "raw" / "odenet" / "deWordNet.xml", events=("end",)):
            if el.tag == "LexicalEntry":
                lemma = el.find("Lemma")
                if lemma is not None:
                    w = lemma.get("writtenForm")
                    for s in el.findall("Sense"):
                        synsets[w].append(s.get("synset"))
                        members[s.get("synset")].append(w)
                el.clear()
        res._odenet_all = (dict(synsets), dict(members))
    return res._odenet_all


def odenet(d, t) -> list[str]:
    synsets, members = _odenet(d.res)
    found = [w for s in synsets.get(t.key, []) for w in members[s] if w != t.key]
    return _ranked(d, sorted(set(found), key=lambda w: (-d.res.zipf_lemma(w), w)))


def _gloss_stems(res, lemma: str) -> set[str]:
    """Stems of the glosses that are one content word ("to increase", "traffic")."""
    out = set()
    for g in res.glosses(lemma):
        content = [w for w in re.findall(r"[a-z]+", g.lower()) if w not in EMPTY_GLOSS_WORDS]
        if len(content) == 1 and len(content[0]) > 2:
            out.add(en_stem(content[0], True))
    return out


def _inverted(res) -> dict[str, list[str]]:
    if not hasattr(res, "_invdict"):
        index = collections.defaultdict(list)
        for german in sorted(res.dictionary):
            for stem in _gloss_stems(res, german):
                index[stem].append(german)
        res._invdict = dict(index)
    return res._invdict


def invdict(d, t) -> list[str]:
    res, index = d.res, _inverted(d.res)
    shared = collections.Counter(w for stem in sorted(_gloss_stems(res, t.key)) for w in index.get(stem, []))
    shared.pop(t.key, None)
    if t.key[:1].isupper():
        gender = res.gender.get(t.key)
        shared = {w: n for w, n in shared.items() if res.gender.get(w) == gender}
    return _ranked(d, sorted(shared, key=lambda w: (-shared[w], -res.zipf_lemma(w), w)))


def _relatives(res, lemma: str) -> list[tuple[str, str]]:
    """(relative, pattern): the word-family base, a participle's verb, -ung ↔ verb."""
    out = []
    base = res.family_base(lemma, lambda w: True)
    if base:
        out.append((base, "base"))
    verb = res.participle_index.get(lemma.lower())
    if verb:
        out.append((verb, "participle"))
    if lemma.endswith("ung"):
        out += [(lemma[:-3].lower() + end, "ung") for end in ("en", "n")
                if (lemma[:-3].lower() + end) in res.lemma_zipf]
    elif lemma[:1].islower() and lemma.endswith("n"):
        noun = lemma[:-2 if lemma.endswith("en") else -1].capitalize() + "ung"
        if noun in res.lemma_zipf:
            out.append((noun, "verb"))
    return list(dict.fromkeys(out))


def morph(d, t) -> list[str]:
    res = d.res
    if any(d.reader.knows(s.word, s.word) for s in res.synonyms(t.key)):
        return []
    found = []
    for rel, pattern in _relatives(res, t.key):
        found.append(rel)
        for s in res.synonyms(rel):
            w = s.word
            if pattern == "ung" and w.endswith("n"):     # verb synonym → its -ung noun
                w = w[:-2 if w.endswith("en") else -1].capitalize() + "ung"
            elif pattern == "verb" and w.endswith("ung"):  # noun synonym → its verb
                w = w[:-3].lower() + "en"
            elif pattern == "participle":
                forms = res.by_lemma_tag.get((w, "VVPP"), {})
                w = max(sorted(forms.values()), key=lambda f: f[1])[0] if forms else ""
            if w in res.lemma_zipf or any((w, tag) in res.by_lemma_tag for tag in ("NN", "ADJA", "ADJD", "VVINF")):
                found.append(w)
    return _ranked(d, [w for w in found if w != t.key])


def compound(d, t) -> list[str]:
    res = d.res
    if not t.key[:1].isupper():
        return []
    head = res.compound_head(t.key, lambda h: True)
    if not head:
        return []
    modifier = t.key[: -len(head)]
    found = [modifier + s.word.lower() for s in res.synonyms(head)]
    for stem in (modifier, modifier.rstrip("s"), modifier.lower()):
        synonyms = res.synonyms(stem)
        found += [s.word.capitalize() + head.lower() for s in synonyms]
        if synonyms:
            break
    found = [w for w in found if w in res.lemma_zipf and w != t.key]
    return _ranked(d, sorted(set(found), key=lambda w: (-res.zipf_lemma(w), w)))
