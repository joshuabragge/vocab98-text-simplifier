"""Experiment (statistics plan WP7): cut relative clauses, appositions and
parentheticals that hold unknown words, up to trim_max_words of the text.

Never a span with a name or a number. Each cut is an Edit of kind "cut", so
it is read and counted like any other change. Meant for factual text.
"""

from __future__ import annotations

CLAUSE_DEPS = {"rc", "app", "par"}
OPEN, CLOSE = {",", "(", "–", "—"}, {",", ")", "–", "—"}


def spans(sent) -> list[tuple[int, int, str]]:
    """(first, past-last, head lemma) of each removable span in a spaCy
    sentence, delimiters included, as document token indices."""
    out = []
    for head in sent:
        if head.dep_ not in CLAUSE_DEPS:
            continue
        idx = sorted(t.i for t in head.subtree if not t.is_punct)
        lo, hi = idx[0], idx[-1] + 1
        doc = sent.doc
        if any(t.is_punct and t.text not in (",", "„", "“", '"', "-", "(", ")") for t in doc[lo:hi]):
            continue
        left = lo - 1
        if left < sent.start or doc[left].text not in OPEN:
            continue
        right = hi
        if right >= sent.end:
            continue
        closer = doc[right].text
        if doc[left].text in ("(", "–", "—"):
            if closer != {"(": ")", "–": "–", "—": "—"}[doc[left].text]:
                continue
            out.append((left, right + 1, head.lemma_))
        elif closer == ",":
            out.append((left, right, head.lemma_))       # keep the closing comma
        elif closer in (".", "!", "?", ";", ":"):
            out.append((left, right, head.lemma_))
    return out


def cut(d, docs) -> int:
    """Apply the best cuts to `d`; docs are the spaCy docs of its paragraphs."""
    from vocab98.pipeline import Edit, apply

    p = d.params
    candidates, base = [], 0
    for doc in docs:
        for sent in doc.sents:
            for lo, hi, lemma in spans(sent):
                inner = [d.toks[base + i] for i in range(lo, hi)]
                if any(t.idx in d.repl or t.pos == "PROPN" or t.tag == "CARD" or any(c.isdigit() for c in t.text)
                       for t in inner):
                    continue
                if not any(t.counted and not d.known(t) for t in inner):
                    continue
                candidates.append((inner, lemma))
        base += len(doc)
    n_words = len(d.counted()) or 1
    used, n = 0, 0
    while d.coverage() < p.target:
        best = None
        for inner, lemma in candidates:
            words = sum(1 for t in inner if t.counted)
            if any(t.idx in d.repl for t in inner) or not words or (used + words) / n_words > p.trim_max_words:
                continue
            for t in inner:
                d.repl[t.idx] = ""
            gain = d.coverage()
            for t in inner:
                del d.repl[t.idx]
            value = ((gain - d.coverage()) / words, -inner[0].idx)
            if value[0] > 0 and (best is None or value > best[0]):
                best = (value, inner, lemma, words)
        if best is None:
            break
        _, inner, lemma, words = best
        sent = inner[0].sent
        changes = {t.idx: "" for t in inner}
        apply(d, [Edit("cut", lemma, None, sent, changes, d.render_sent(sent, original=True),
                       d.render_sent(sent, extra=changes))], known=True)
        used, n = used + words, n + 1
    return n
