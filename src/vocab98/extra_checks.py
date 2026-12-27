"""Extra checks on rewritten German sentences (not wired into the gates by default).

Both entry points take German sentences and return short issue strings;
an empty list means no problem was found.
"""

import re
from difflib import SequenceMatcher

_FINITE_TAGS = {"VVFIN", "VAFIN", "VMFIN"}
_CONTENT_POS = {"NOUN", "VERB", "ADJ"}


def form_issues(nlp, before, after):
    """Compare the rewrite against the original and flag mechanical damage."""
    issues = []
    before_doc, after_doc = nlp(before), nlp(after)

    def ellipses(doc):
        return sum(t.text.count("...") + t.text.count("\u2026") for t in doc)

    if ellipses(after_doc) > ellipses(before_doc):
        issues.append("ellipsis")

    def sich(doc):
        return sum(1 for t in doc if t.text.lower() == "sich")

    if sich(after_doc) > sich(before_doc):
        issues.append("sich doubled")

    def ptkzu(doc):
        return sum(1 for t in doc if t.text.lower() == "zu" and t.tag_ == "PTKZU")

    if ptkzu(after_doc) < ptkzu(before_doc):
        issues.append("zu lost")

    def finite(doc):
        return sum(1 for t in doc if t.tag_ in _FINITE_TAGS)

    if finite(after_doc) < finite(before_doc):
        issues.append("finite verb lost")

    def verb_pair_lemma(doc):
        verbs = [t for t in doc if t.pos_ == "VERB"]
        return any(
            a.lemma_ == b.lemma_ for a, b in zip(verbs, verbs[1:])
        )

    if verb_pair_lemma(after_doc) and not verb_pair_lemma(before_doc):
        issues.append("verb repeated")

    return issues


def sense_issues(res, nlp, english_before, before, after):
    """Flag one-for-one replacements whose glosses point at different senses."""
    import vocab98.resources

    before_doc, after_doc = nlp(before), nlp(after)
    btoks = [t for t in before_doc if not t.is_space]
    atoks = [t for t in after_doc if not t.is_space]

    def stems(gloss):
        return {
            vocab98.resources.en_stem(w, True)
            for w in re.findall(r"[a-z]+", gloss.lower())
            if len(w) > 2
        }

    issues = []
    sm = SequenceMatcher(
        None,
        [t.text.lower() for t in btoks],
        [t.text.lower() for t in atoks],
    )
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag != "replace" or i2 - i1 != 1 or j2 - j1 != 1:
            continue
        tb, ta = btoks[i1], atoks[j1]
        if tb.lemma_ == ta.lemma_:
            continue
        if tb.pos_ not in _CONTENT_POS or ta.pos_ not in _CONTENT_POS:
            continue
        go = res.short_glosses(tb.lemma_)
        gn = res.short_glosses(ta.lemma_)
        if not go or not gn:
            continue
        sense = [g for g in go if stems(g) & stems(english_before)] or go
        if not (set().union(*(stems(g) for g in sense))
                & set().union(*(stems(g) for g in gn))):
            issues.append(f"no shared sense: {tb.text} -> {ta.text}")
    return issues
