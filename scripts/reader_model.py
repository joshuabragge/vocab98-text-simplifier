"""Experiment (statistics plan WP6): P(known | word), fitted from the reader's
own export, five-fold. Prints counts and scores only, never words; nothing
fitted is written to disk.

    .venv/bin/python scripts/reader_model.py

Known = LingQ level 3+, not known = levels 1-2 (words the reader has met).
"Ignored" words are left out of the fit. Words never saved have no label, so
the held-out scores say nothing about them.
"""

from __future__ import annotations

import json

import numpy as np

from vocab98 import acceptance, cognates, paths, pipeline, readers, resources

SUFFIXES = ("ung", "keit", "heit", "lich", "isch", "ig", "bar", "ieren")
RULES_FLOOR = pipeline.Params().known_zipf_floor


def auc(y: np.ndarray, p: np.ndarray) -> float:
    order = np.argsort(p, kind="stable")
    ranks = np.empty(len(p))
    ranks[order] = np.arange(1, len(p) + 1)
    for v in np.unique(p):
        ranks[p == v] = ranks[p == v].mean()
    pos = y.sum()
    return float((ranks[y == 1].sum() - pos * (pos + 1) / 2) / (pos * (len(y) - pos)))


class Features:
    def __init__(self, res, params):
        self.res, self.p, self.fixed = res, params, {}

    def of(self, lemma: str, known) -> list[float]:
        res, p = self.res, self.p
        if lemma not in self.fixed:
            z, g = res.zipf_lemma(lemma), res.zipf_general(lemma)
            cog = bool(cognates.matching_glosses(res.glosses(lemma), lemma, p.cognate_match,
                                                 p.cognate_min_ratio, p.cognate_min_len))
            self.fixed[lemma] = [z, g or z, min(z, g or z), len(lemma), float(cog), float(lemma[:1].isupper()),
                                 *(float(lemma.lower().endswith(s)) for s in SUFFIXES)]
        head = res.compound_head(lemma, known) if lemma[:1].isupper() else None
        return self.fixed[lemma] + [float(res.family_base(lemma, known) is not None), float(head is not None)]

    def rules(self, lemma: str, known) -> bool:
        """What the pipeline counts as known without the reader's list."""
        row = self.of(lemma, known)
        return row[2] >= RULES_FLOOR or bool(row[4]) or bool(row[-2])


def main() -> None:
    res = resources.load()
    params = pipeline.Params()
    feats = Features(res, params)
    words = json.loads((paths.DATA / "de.json").read_text(encoding="utf-8"))["words"]
    lemmatize = readers._lemmatizer(res)
    levels: dict[str, int] = {}
    for e in words:
        term, level = (e.get("term") or "").strip(), readers.EXPORT_LEVELS.get(e.get("status", ""))
        if term and level and e["status"] != "ignored" and " " not in term:
            levels[term.lower()] = max(level, levels.get(term.lower(), 0))
    terms = sorted(levels)
    by_lemma: dict[str, int] = {}
    for term, lemma in zip(terms, lemmatize(terms)):
        if lemma[:1].islower() and res.gender.get(lemma.capitalize()) and not res.gender.get(lemma):
            lemma = lemma.capitalize()
        by_lemma[lemma] = max(levels[term], by_lemma.get(lemma, 0))
    lemmas = sorted(by_lemma)
    y = np.array([by_lemma[x] >= 3 for x in lemmas], float)
    fold = np.random.RandomState(0).randint(0, 5, len(lemmas))
    print(f"{len(lemmas)} saved lemmas, {int(y.sum())} known (level 3+), {int(len(y) - y.sum())} not")

    prob, rule, zipf = np.zeros(len(y)), np.zeros(len(y)), np.zeros(len(y))
    for k in range(5):
        train = {lemmas[i].lower() for i in range(len(y)) if fold[i] != k and y[i]}
        known = lambda w, seen=train: w.lower() in seen
        x = np.array([feats.of(w, known) for w in lemmas])
        model = acceptance.fit(x[fold != k], y[fold != k])
        for i in np.flatnonzero(fold == k):
            prob[i] = acceptance.score(model, list(x[i]))
            rule[i] = feats.rules(lemmas[i], known)
            zipf[i] = x[i][2]
    print(f"held-out AUC: model {auc(y, prob):.3f}, frequency alone {auc(y, zipf):.3f}, "
          f"current rules {auc(y, rule):.3f}")
    n = int(rule.sum())
    print(f"current rules call {n} held-out words known; {y[rule == 1].mean():.1%} are")
    top = np.argsort(-prob, kind="stable")[:n]
    print(f"the model's {n} most likely words: {y[top].mean():.1%} are known")
    for thr in (0.5, 0.8, 0.9, 0.95):
        sel = prob >= thr
        if sel.any():
            print(f"P ≥ {thr}: {int(sel.sum())} words, {y[sel].mean():.1%} known")
    print("calibration (predicted → observed):")
    for lo in np.arange(0, 1, 0.1):
        sel = (prob >= lo) & (prob < lo + 0.1)
        if sel.any():
            print(f"  {prob[sel].mean():.2f} → {y[sel].mean():.2f}  (n={int(sel.sum())})")

    # the six texts: expected coverage next to core coverage
    train = {lemmas[i].lower() for i in range(len(y)) if y[i]}
    known = lambda w: w.lower() in train
    model = acceptance.fit(np.array([feats.of(w, known) for w in lemmas]), y)
    reader = readers.load(res, str(paths.DATA / "de.json"), 3)
    print(f"{'text':34} {'core':>6} {'expected':>8} {'unknown tokens':>14} {'P≥0.8 of them':>13}")
    for tp in sorted((paths.DATA / "texts").glob("*.txt")):
        paras = [x for x in tp.read_text(encoding="utf-8").splitlines() if x.strip()]
        d = pipeline.Doc(res, pipeline.analyse(res, paras, params), reader, params)
        toks = d.counted()
        unknown = [t for t in toks if not d.known(t)]
        ps = [acceptance.score(model, feats.of(t.key, known)) for t in unknown]
        core = d.coverage()
        # gloss-once repeats are already covered in core; add P only for the rest
        seen, extra = set(), 0.0
        for t, q in zip(unknown, ps):
            if d.params.gloss_once_nouns and t.pos == "NOUN":
                if t.key in seen:
                    continue
                seen.add(t.key)
            extra += q
        print(f"{tp.stem:34} {core:6.1%} {core + extra / len(toks):8.1%} {len(unknown):14} "
              f"{sum(q >= 0.8 for q in ps):13}")


if __name__ == "__main__":
    main()
