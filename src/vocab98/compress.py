"""Extractive compression, optional (Params.compress), run before replacement.

Classical and unsupervised on purpose: no model beyond the word vectors
spaCy already loads. Meant for news and encyclopedic text; it breaks
stories, so it is off by default and the caller decides.

1. Parentheticals go: "(kurz DB AG oder DB)", "(BMV)", "(1961–1989)".
2. Importance per sentence = centrality × position prior.
   - Centrality: PageRank over cosine similarity of mean content-word
     vectors (TextRank, Mihalcea & Tarau 2004), with word vectors instead
     of TF-IDF so German compounds still overlap (Grenzanlage ~ Grenze).
   - Position: the first sentence of a paragraph gets a bonus. Lead
     sentences are hard to beat in news and Wikipedia; PacSum (Zheng &
     Lapata 2019) gains over TextRank mainly from position.
3. Selection: cost-scaled greedy under a token budget (Lin & Bilmes 2011)
   with an MMR redundancy penalty (Carbonell & Goldstein 1998):
       gain(s) = importance(s) / (1 + unknown(s))^beta − mu · max sim(s, kept)
       pick argmax gain(s) / length(s)^r  until compress_keep of tokens
   The first sentence of the text always stays.
4. Reference guard: a kept sentence that opens with a referring word
   (Dies, Sie, Damit, Dabei, …) keeps the sentence before it, even past
   the budget, so "Dies geschah …" never dangles.

Proxies for what survived (no reference summaries exist for our texts):
importance kept (share of total importance) and names/numbers kept.
"""

from __future__ import annotations

import numpy as np

CONTENT_POS = {"NOUN", "PROPN", "VERB", "ADJ"}
REFERRING = {
    "dies", "diese", "dieser", "dieses", "diesem", "diesen", "er", "sie", "es", "ihm", "ihr",
    "ihre", "ihren", "sein", "seine", "seinen", "damit", "dabei", "dadurch", "dafür", "dagegen",
    "daher", "darauf", "danach", "deshalb", "deswegen", "dort", "derselbe", "dieselbe",
    "jener", "jene", "solche", "solch", "zudem", "außerdem", "ebenfalls", "auch",
}


def drop_parentheticals(d) -> int:
    n = 0
    for toks in d.by_sent.values():
        depth, start = 0, None
        for i, t in enumerate(toks):
            if t.text == "(":
                if depth == 0:
                    start = i
                depth += 1
            elif t.text == ")" and depth:
                depth -= 1
                if depth == 0 and start is not None:
                    inner = toks[start:i + 1]
                    if len(inner) < 0.6 * len(toks):  # keep a bracket that is most of the sentence
                        d.dropped_toks.update(t.idx for t in inner)
                        n += 1
                    start = None
    return n


def _vectors(d, sents: list[int]) -> np.ndarray:
    vocab = d.res.nlp.vocab
    rows = []
    for s in sents:
        vs = [vocab[t.lemma].vector for t in d.by_sent[s]
              if t.pos in CONTENT_POS and t.idx not in d.dropped_toks and vocab[t.lemma].has_vector]
        rows.append(np.mean(vs, axis=0) if vs else np.zeros(vocab.vectors_length))
    m = np.array(rows)
    norms = np.linalg.norm(m, axis=1, keepdims=True)
    norms[norms == 0] = 1
    return m / norms


def _pagerank(sim: np.ndarray, damping: float = 0.85, iters: int = 60) -> np.ndarray:
    sim = np.clip(sim.copy(), 0, None)
    np.fill_diagonal(sim, 0)
    rows = sim.sum(axis=1, keepdims=True)
    rows[rows == 0] = 1
    trans = sim / rows
    n = len(sim)
    score = np.full(n, 1.0 / n)
    for _ in range(iters):
        score = (1 - damping) / n + damping * trans.T @ score
    return score


def importance(d, sents: list[int]) -> tuple[dict[int, float], np.ndarray]:
    p = d.params
    m = _vectors(d, sents)
    sim = m @ m.T
    central = _pagerank(sim)
    first_in_para = set()
    seen_para = set()
    for s in sents:
        para = d.by_sent[s][0].para
        if para not in seen_para:
            first_in_para.add(s)
            seen_para.add(para)
    imp = {s: float(c) * (1 + p.compress_position_bonus * (s in first_in_para))
           for s, c in zip(sents, central)}
    return imp, sim


def compress(d) -> dict:
    p = d.params
    n_paren = drop_parentheticals(d) if p.drop_parentheticals else 0
    sents = sorted(s for s in d.by_sent if s not in d.dropped_sents)
    if len(sents) < 3:
        return {"parentheticals": n_paren, "sentences_kept": len(sents), "sentences_total": len(sents)}
    imp, sim = importance(d, sents)
    pos = {s: i for i, s in enumerate(sents)}
    size = {s: max(1, sum(1 for t in d.by_sent[s] if t.counted and d.alive(t))) for s in sents}
    unknown = {s: sum(1 for t in d.by_sent[s] if t.counted and d.alive(t) and not d.known(t))
               for s in sents}
    value = {s: imp[s] / (1 + unknown[s]) ** p.compress_beta for s in sents}
    top = max(value.values()) or 1.0
    total = sum(size.values())
    budget = p.compress_keep * total

    keep = [sents[0]]
    used = size[sents[0]]
    rest = set(sents[1:])
    while rest and used < budget:
        def gain(s):
            redundancy = max(sim[pos[s], pos[k]] for k in keep)
            return (value[s] / top - p.compress_mmr * max(redundancy, 0)) / size[s] ** p.compress_cost_r
        best = max(rest, key=lambda s: (gain(s), -s))
        keep.append(best)
        used += size[best]
        rest.discard(best)

    # reference guard: "Dies geschah …" keeps the sentence it points back to
    kept = set(keep)
    for s in sorted(kept):
        first = next((t for t in d.by_sent[s] if t.text.isalpha()), None)
        prev = sents[pos[s] - 1] if pos[s] > 0 else None
        if (first is not None and first.text.lower() in REFERRING and prev is not None
                and prev not in kept and d.by_sent[prev][0].para == d.by_sent[s][0].para):
            kept.add(prev)
            used += size[prev]
    d.dropped_sents.update(s for s in sents if s not in kept)
    return {
        "parentheticals": n_paren,
        "sentences_kept": len(kept),
        "sentences_total": len(sents),
        "tokens_kept_share": round(used / max(total, 1), 3),
        "importance_kept": round(sum(imp[s] for s in kept) / max(sum(imp.values()), 1e-9), 3),
    }


def content_retained(d) -> dict:
    """Share of distinct names and numbers that survive (parentheticals and
    dropped sentences both count as losses)."""
    def items(alive_only: bool) -> set[str]:
        out = set()
        for t in d.toks:
            if alive_only and (t.sent in d.dropped_sents or t.idx in d.dropped_toks):
                continue
            if t.pos == "PROPN" or t.tag == "CARD":
                out.add(t.text)
        return out
    before, after = items(False), items(True)
    return {"names_numbers_kept": round(len(after) / max(len(before), 1), 3)}


def trim_to_target(d) -> dict:
    """After the edits, drop the fewest, least important sentences needed to
    reach the target (design §26, §31), within two caps: at most
    trim_max_words of the counted words and trim_max_importance of the
    sentence importance. Never the first sentence, nor a sentence the next
    one points back to ("Dies geschah …"). List-like sentences (no verb:
    board-member lines, enumerations) are preferred. Off by default
    (Params.trim_to_target); like compression, not for stories.

    Greedy: each step drops the sentence with the best coverage gain per
    unit of importance; stops at the target, at a cap, or when no drop
    helps. Cuts are recorded in d.dropped_sents, so rendering leaves them
    out and the report can show them."""
    p = d.params
    sents = sorted(s for s in d.by_sent if s not in d.dropped_sents)
    start = cur = d.coverage()
    out = {"trimmed_sentences": 0, "trimmed_words_share": 0.0, "trimmed_importance": 0.0,
           "coverage_before_trim": round(start, 4), "trimmed": []}
    if len(sents) < 3 or start >= p.target:
        return out
    imp, _ = importance(d, sents)
    total_imp = sum(imp.values()) or 1.0
    words = {s: sum(1 for t in d.by_sent[s] if t.counted and d.alive(t)) for s in sents}
    n_words = sum(words.values()) or 1
    pos = {s: i for i, s in enumerate(sents)}

    def points_back(s):   # s starts with Dies, Sie, Damit … (same paragraph as the one before)
        first = next((t for t in d.by_sent[s] if t.text.isalpha()), None)
        return first is not None and first.text.lower() in REFERRING

    def protected(s):
        if pos[s] == 0:
            return True
        nxt = sents[pos[s] + 1] if pos[s] + 1 < len(sents) else None
        return (nxt is not None and nxt not in d.dropped_sents and points_back(nxt)
                and d.by_sent[nxt][0].para == d.by_sent[s][0].para)

    def listlike(s):
        return not any(t.pos in ("VERB", "AUX") for t in d.by_sent[s])

    cut, lost = 0, 0.0
    while cur < p.target:
        best = None
        for s in sents:
            if (s in d.dropped_sents or not words[s] or protected(s) or (p.trim_only_lists and not listlike(s))
                    or (cut + words[s]) / n_words > p.trim_max_words
                    or lost + imp[s] / total_imp > p.trim_max_importance):
                continue
            d.dropped_sents.add(s)
            c = d.coverage()
            d.dropped_sents.discard(s)
            if c <= cur:
                continue
            value = (c - cur) / (imp[s] / total_imp + 1e-3) * (1.5 if listlike(s) else 1.0)
            if best is None or value > best[0]:
                best = (value, s, c)
        if best is None:
            break
        _, s, cur = best
        d.dropped_sents.add(s)
        cut += words[s]
        lost += imp[s] / total_imp
        out["trimmed"].append(s)
    out.update({"trimmed_sentences": len(out["trimmed"]), "trimmed_words_share": round(cut / n_words, 4),
                "trimmed_importance": round(lost, 4), "coverage_after_trim": round(cur, 4)})
    return out

