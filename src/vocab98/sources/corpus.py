"""Candidates from the Leipzig n-gram tables (statistics plan WP4).

distrib: nearest words by left and right neighbours (PPMI + SVD).
ngramfill: words that read well in the slot.
"""

from __future__ import annotations

import collections
import math

import numpy as np

from vocab98.ngram import ALPHA, BITS, BOS, EOS, UNK, words

WORDS, CONTEXTS, DIMS = 60000, 20000, 200


def _family(tag: str) -> str | None:
    from vocab98.pipeline import _family

    return _family(tag)


def _lemmas(res) -> dict[str, list[tuple[str, str]]]:
    """lowercased form → [(lemma, family)], most frequent first."""
    if not hasattr(res, "_form_lemmas"):
        counts: dict = collections.defaultdict(collections.Counter)
        for (lemma, tag), table in res.by_lemma_tag.items():
            fam = _family(tag)
            if fam:
                for form, n in table.values():
                    counts[form.lower()][(lemma, fam)] += n
        res._form_lemmas = {f: [k for k, _ in sorted(c.items(), key=lambda kv: (-kv[1], kv[0]))]
                            for f, c in counts.items()}
    return res._form_lemmas


def vectors(lm, n_words: int = WORDS, n_ctx: int = CONTEXTS, dims: int = DIMS):
    """(word id → row, L2-normalised vectors) from the bigram table."""
    from scipy import sparse
    from scipy.sparse.linalg import svds

    uni_keys, uni_counts = lm.tables[1]
    ids = np.asarray(uni_keys).astype(np.int64)
    order = np.lexsort((ids, -np.asarray(uni_counts).astype(np.int64)))
    ids = ids[order]
    ids = ids[(ids != BOS) & (ids != EOS) & (ids != UNK)]
    rows, ctx = ids[:n_words], ids[:n_ctx]
    row_of = np.full(1 << BITS, -1, np.int64)
    ctx_of = np.full(1 << BITS, -1, np.int64)
    row_of[rows] = np.arange(len(rows))
    ctx_of[ctx] = np.arange(len(ctx))

    keys, counts = lm.tables[2]
    keys = np.asarray(keys).astype(np.uint64)
    a = (keys >> np.uint64(BITS)).astype(np.int64)
    b = (keys & np.uint64((1 << BITS) - 1)).astype(np.int64)
    c = np.asarray(counts).astype(np.float64)
    right = (row_of[a] >= 0) & (ctx_of[b] >= 0)   # b follows a
    left = (row_of[b] >= 0) & (ctx_of[a] >= 0)    # a precedes b
    i = np.concatenate([row_of[a[right]], row_of[b[left]]])
    j = np.concatenate([ctx_of[b[right]], ctx_of[a[left]] + len(ctx)])
    v = np.concatenate([c[right], c[left]])
    m = sparse.csr_matrix((v, (i, j)), shape=(len(rows), 2 * len(ctx))).tocoo()

    total = m.data.sum()
    p_row = np.asarray(m.tocsr().sum(axis=1)).ravel() / total
    col = np.asarray(m.tocsc().sum(axis=0)).ravel() ** 0.75
    p_col = col / col.sum()
    pmi = np.log(m.data / total / (p_row[m.row] * p_col[m.col]))
    keep = pmi > 0
    m = sparse.csr_matrix((pmi[keep], (m.row[keep], m.col[keep])), shape=m.shape)
    k = min(dims, min(m.shape) - 1)
    u, s, _ = svds(m, k=k, v0=np.ones(min(m.shape)))
    vec = (u * np.sqrt(s)).astype(np.float32)
    norm = np.linalg.norm(vec, axis=1, keepdims=True)
    norm[norm == 0] = 1
    return row_of, rows, vec / norm


def _vectors(res):
    if not hasattr(res, "_dist"):
        res._dist = vectors(res.ngram)
    return res._dist


def _vector(res, lemma: str):
    row_of, _, vec = _vectors(res)
    i = res.ngram.vocab.get(lemma.lower())
    return None if i is None or row_of[i] < 0 else vec[row_of[i]]


def similarity(res, a: str, b: str) -> float:
    va, vb = _vector(res, a), _vector(res, b)
    return 0.0 if va is None or vb is None else float(va @ vb)


def _word_of(res) -> dict[int, str]:
    if not hasattr(res, "_id_words"):
        res._id_words = {i: w for w, i in res.ngram.vocab.items()}
    return res._id_words


def _take(d, t, ids, limit: int = 20) -> list[str]:
    """Word ids, best first → reader-known lemmas of t's part of speech."""
    res, fam = d.res, _family(t.tag)
    lemmas, word_of = _lemmas(res), _word_of(res)
    out: list[str] = []
    for i in ids:
        for lemma, f in lemmas.get(word_of.get(int(i), ""), []):
            if f == fam and lemma != t.key and lemma not in out and d.reader.knows(lemma, lemma):
                out.append(lemma)
        if len(out) >= limit:
            break
    return out[:limit]


def distrib(d, t) -> list[str]:
    res = d.res
    if res.ngram is None or _family(t.tag) is None:
        return []
    v = _vector(res, t.key)
    if v is None:
        v = _vector(res, t.text)
    if v is None:
        return []
    _, rows, vec = _vectors(res)
    sim = vec @ v
    near = np.lexsort((rows, -sim))[:200]
    return _take(d, t, rows[near])


def _span(lm, order: int, prefix: tuple[int, ...]):
    """Ids and counts of every n-gram of `order` starting with `prefix`."""
    keys, counts = lm.tables[order]
    lo = 0
    for i in prefix:
        lo = (lo << BITS) | i
    lo <<= BITS
    a = int(np.searchsorted(keys, np.uint64(lo)))
    b = int(np.searchsorted(keys, np.uint64(lo + (1 << BITS))))
    ids = (np.asarray(keys[a:b]).astype(np.uint64) & np.uint64((1 << BITS) - 1)).astype(np.int64)
    return ids, np.asarray(counts[a:b]).astype(np.int64)


def fill(lm, before: list[str], after: list[str], top: int = 200) -> list[int]:
    """Word ids for the slot between `before` and `after`, best fit first."""
    h1, h2 = ([BOS, BOS] + lm.ids(before))[-2:]
    n1, n2 = (lm.ids(after) + [EOS, EOS])[:2]
    ids, counts = _span(lm, 3, (h1, h2))
    if len(ids) < 50:
        more, more_n = _span(lm, 2, (h2,))
        ids, counts = np.concatenate([ids, more]), np.concatenate([counts, more_n])
    order = np.lexsort((ids, -counts))
    scored, seen = [], set()
    for w in ids[order]:
        w = int(w)
        if w in seen or w in (BOS, EOS, UNK):
            continue
        seen.add(w)
        fit = (math.log(lm.sb(w, h1, h2)) + math.log(lm.sb(n1, h2, w)) + math.log(lm.sb(n2, w, n1))) / 3
        unigram = math.log(max(lm.count((w,)), 0.5) / lm.total) - math.log(ALPHA)
        scored.append((-(fit - unigram / 3), w))
        if len(seen) >= top:
            break
    return [w for _, w in sorted(scored)]


def ngramfill(d, t) -> list[str]:
    if d.res.ngram is None or _family(t.tag) is None:
        return []
    sent = d.by_sent[t.sent]
    pos = sent.index(t)
    before = words("".join(x.text + x.ws for x in sent[:pos] if d.alive(x)))
    after = words("".join(x.text + x.ws for x in sent[pos + 1:] if d.alive(x)))
    return _take(d, t, fill(d.res.ngram, before, after))
