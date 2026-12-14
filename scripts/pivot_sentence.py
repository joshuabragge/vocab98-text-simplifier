"""Round-trip translation as a paraphraser, gated by the statistical checks
(spec §22). No generative LLM: two small translation models (opus-mt
de→en, en→de, ~300 MB each), all local and deterministic.

Per sentence that still has uncovered words (most first, until the target):
German → English (3-best) → German (4-best each) gives up to 12
paraphrases. Translation models tend to return the most common phrasing,
which is the point. Every candidate passes the same counted gates as the
on-device rewriter (§20–21): degenerate, facts/roles, coverage gain,
German sanity, strict LanguageTool, agreement, n-gram fit, NLI both ways.
Best survivor accepted; none → the sentence stays. Two rounds (round two
paraphrases round one's output).

    .venv/bin/python scripts/pivot_sentence.py data/texts/wiki-deutsche_bahn.txt --out data/pivot
"""

from __future__ import annotations

import argparse
import collections
import json
import pathlib
import time

from vocab98 import agreement, checks, pipeline, readers, resources, review
from vocab98.article import Article
from vocab98.ngram import words as lm_words
from vocab98.roundtrip import Pivot


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("original", type=pathlib.Path)
    ap.add_argument("--reader", help="a Lichtung export (.json), a word list (.txt) or A2/B1/B2; default data/de.json if present, else B1")
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--entail-min", type=float, default=0.5)
    ap.add_argument("--ngram-min", type=float, default=-1.0)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    res = resources.load()
    reader = readers.load(res, args.reader)
    checker, nli, pivot = checks.Checker(), review.NLI(), Pivot()
    original = [ln for ln in args.original.read_text(encoding="utf-8").splitlines() if ln.strip()]
    art = Article(res, reader, original)
    orig_sents = [list(s) for s in art.sents]
    d0 = art.doc()
    keep = set(pipeline.choose_protected(d0))
    cov0, full0 = d0.coverage(), d0.coverage_full()
    print(f"start: core {cov0:.3f} full {full0:.3f}", flush=True)
    funnel, log = collections.Counter(), []

    for rnd in range(1, args.rounds + 1):
        todo = sorted(((len(w), pi, si) for pi, ss in enumerate(art.sents) for si, s in enumerate(ss)
                       if (w := art.uncovered_words(s, keep))), key=lambda x: -x[0])
        for _, pi, si in todo:
            if art.doc().coverage() >= art.p.target:
                break
            cur, orig = art.sents[pi][si], orig_sents[pi][si]
            n_cur = len(art.uncovered_words(cur, keep))
            best = None
            for cand in pivot.paraphrases(cur):
                funnel["candidates"] += 1
                cand = " ".join(cand.split())
                if cand == cur or not (0.6 * len(cur) <= len(cand) <= 1.8 * len(cur)):
                    funnel["1 degenerate"] += 1
                    continue
                if review.fact_issues(res.nlp, orig, cand)[0]:
                    funnel["3 facts/roles"] += 1
                    continue
                if art.p.keep_meaning_adverbs and pipeline.lost_meaning_adverbs(res, orig, cand):
                    funnel["3b meaning adverb lost"] += 1
                    continue
                gain = n_cur - len(art.uncovered_words(cand, keep, context=cur))
                if gain <= 0:
                    funnel["4 no coverage gain"] += 1
                    continue
                if checks.german_sanity(res, orig, cand):
                    funnel["5a German sanity"] += 1
                    continue
                if checks.new_grammar_errors(orig, cand, strict=True):
                    funnel["5b grammar"] += 1
                    continue
                if agreement.new_agreement_errors(res.nlp, orig, cand):
                    funnel["5c agreement"] += 1
                    continue
                fit = res.ngram.compare(lm_words(cur), lm_words(cand)) if res.ngram else 0.0
                if fit is not None and fit < args.ngram_min:
                    funnel["6 n-gram fit"] += 1
                    continue
                o_en, c_en = checker.mt.translate([orig, cand])
                kept, supported = nli(c_en, o_en), nli(o_en, c_en)
                if (min(kept["entail"], supported["entail"]) < args.entail_min
                        or max(kept["contra"], supported["contra"]) >= 0.5):
                    funnel["7 claims (NLI)"] += 1
                    continue
                funnel["passed"] += 1
                score = gain * 10 + min(kept["entail"], supported["entail"]) + 0.2 * (fit or 0)
                if best is None or score > best[0]:
                    best = (score, cand, gain)
            if best:
                art.sents[pi][si] = best[1]
                funnel["sentences changed"] += 1
                log.append({"para": pi + 1, "before": cur, "after": best[1], "gain": best[2]})
            else:
                funnel["sentences unchanged"] += 1
        d = art.doc()
        print(f"round {rnd}: core {d.coverage():.3f} full {d.coverage_full():.3f}", flush=True)

    final = art.paragraphs()
    (args.out / "final.txt").write_text("\n".join(final) + "\n", encoding="utf-8")
    (args.out / "accepted.json").write_text(json.dumps(log, indent=2, ensure_ascii=False), encoding="utf-8")
    d = art.doc()
    rev = review.review(original, final, res, checker, nli)
    (args.out / "review.json").write_text(json.dumps(rev, indent=2, ensure_ascii=False), encoding="utf-8")
    summary = {"core": [round(cov0, 4), round(d.coverage(), 4)], "full": [round(full0, 4), round(d.coverage_full(), 4)],
               "review_pass": sum(r["ok"] for r in rev), "paragraphs": len(rev), "funnel": dict(funnel),
               "seconds": round(time.time() - t0)}
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
