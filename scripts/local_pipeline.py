"""The on-device foundation, end to end, with timings (spec §23).

  stage 1  statistics: pipeline.run (counting rules, learning budget,
           synonyms / compounds / deletions, swap checks)
  stage 2  round-trip paraphrasing of what's still hard (opus-mt de→en→de),
           gated by deterministic checks + lexical anchoring (anchor.py) +
           meaning both ways through an *independent* translator (Apple's
           on-device Translation framework, appletranslate/) and local NLI
  stage 3  review.py on the result

No generative LLM anywhere. Every stage and every gate is timed.

    .venv/bin/python scripts/local_pipeline.py data/texts/wiki-deutsche_bahn.txt --out data/local/db
"""

from __future__ import annotations

import argparse
import collections
import contextlib
import json
import pathlib
import time

TIMES: collections.Counter = collections.Counter()
CALLS: collections.Counter = collections.Counter()
STAGE = ["0"]


def instrument(obj, attr: str, label: str) -> None:
    """Wrap obj.attr so each call is timed under '<stage> · label'."""
    fn = getattr(obj, attr)

    def wrapper(*a, **k):
        t = time.perf_counter()
        try:
            return fn(*a, **k)
        finally:
            name = f"{STAGE[0]} · {label}"
            TIMES[name] += time.perf_counter() - t
            CALLS[name] += 1
    setattr(obj, attr, wrapper)


@contextlib.contextmanager
def timed(name: str):
    t = time.perf_counter()
    try:
        yield
    finally:
        TIMES[name] += time.perf_counter() - t
        CALLS[name] += 1


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("text", type=pathlib.Path)
    ap.add_argument("--reader", help="a Lichtung export (.json), a word list (.txt) or A2/B1/B2; default data/de.json if present, else B1")
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--entail-min", type=float, default=0.5)
    ap.add_argument("--ngram-min", type=float, default=-1.0)
    ap.add_argument("--review", action="store_true", help="run review.py on the result (slow)")
    # Shortcuts that can change the output (§23 benchmark): turn them off to compare.
    ap.add_argument("--generator", default="ct2-fp32",
                    help="ct2-fp32 (default): CTranslate2 float32, batched; same output as hf, ~2x faster. "
                         "ct2-int8: 4x smaller and a little faster, but output depends on batch composition "
                         "and more wrong sentences get through (§23). hf: the original PyTorch models. "
                         "ollama:<model>: an Ollama model as the paraphraser. Anything else exits with "
                         "an error after parsing")
    ap.add_argument("--exhaustive", action="store_true",
                    help="run the expensive gates on every survivor and pick the best by the full score, "
                         "instead of stopping at the first that passes in (gain, fit) order")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                    help="override a pipeline.Params setting for stage 1 (repeatable: KEY=VALUE)")
    args = ap.parse_args()
    from lab import parse_set
    if args.generator in ("ct2-fp32", "ct2-int8", "hf"):
        gen_model = None
    elif args.generator.startswith("ollama:") and args.generator[7:]:
        gen_model = args.generator[7:]   # the part after the first colon
    else:
        ap.error("--generator must be 'ct2-fp32', 'ct2-int8', 'hf' or 'ollama:<model>'")
    if parse_set(args.set).get("round_trip_ban") and args.generator not in ("ct2-fp32", "ct2-int8"):
        ap.error("round_trip_ban needs a ct2 generator ('ct2-fp32' or 'ct2-int8')")
    args.out.mkdir(parents=True, exist_ok=True)
    t_all = time.perf_counter()

    with timed("0 load: spaCy, packs, n-grams, dictionaries"):
        from vocab98 import agreement, anchor, checks, paths, pipeline, readers, resources, review
        from vocab98.article import Article
        from vocab98.ngram import words as lm_words
        from vocab98.roundtrip import CT2Pivot
        res = resources.load()
        reader = readers.load(res, args.reader)
    with timed("0 load: translation models, NLI, Apple Translation"):
        if args.generator == "ct2-int8":
            pivot = CT2Pivot(paths.DATA / "ct2", compute_type="int8")
        elif args.generator == "ct2-fp32":
            pivot = CT2Pivot(paths.DATA / "ct2-fp32", compute_type="float32")
        elif args.generator == "hf":
            from vocab98.roundtrip import Pivot
            hf = Pivot()
            pivot = type("HFPivot", (), {"paraphrase_batch": staticmethod(
                lambda sents: [[c for c in hf.paraphrases(s) if c != s] for s in sents])})()
        else:   # ollama:<model>, validated above
            from vocab98.roundtrip import OllamaPivot
            pivot = OllamaPivot(gen_model)
        from vocab98.apple import AppleTranslate
        checker, nli, apple = checks.Checker(), review.NLI(), AppleTranslate()

    original = [ln for ln in args.text.read_text(encoding="utf-8").splitlines() if ln.strip()]
    instrument(checker.mt, "translate", "opus-mt de→en (meaning checks)")
    instrument(checker.emb, "cosine", "sentence embeddings")
    instrument(checks, "new_grammar_errors", "LanguageTool")
    instrument(pipeline, "analyse", "spaCy analysis")
    instrument(res.ngram, "compare", "n-gram")
    STAGE[0] = "1"

    # -- stage 1: statistics ---------------------------------------------------
    with timed("1 statistics (whole stage)"):
        r1 = pipeline.run(res, checker, original, reader, pipeline.Params(**parse_set(args.set)))
    after1 = r1.paragraphs_after
    (args.out / "stats.txt").write_text("\n\n".join(after1) + "\n", encoding="utf-8")
    m1 = r1.metrics
    print(f"stage 1: core {m1['coverage_before']:.3f} → {m1['coverage_after']:.3f}, "
          f"{sum(m1['edits'].values())} edits, {TIMES['1 statistics (whole stage)']:.0f}s", flush=True)

    # -- stage 2: round trip ------------------------------------------------------
    # Speed (§23): paraphrases for every hard sentence generated in one
    # CTranslate2 batch per round; candidates parsed in one spaCy batch; the
    # cheap deterministic gates run on every candidate, the expensive ones
    # (LanguageTool, Apple Translation, NLI) only in score order until one
    # candidate passes; article coverage recomputed only after a change.
    STAGE[0] = "2"
    t2 = time.perf_counter()
    art = Article(res, reader, after1)
    keep = set(r1.protected)
    funnel, log = collections.Counter(), []
    with timed("2 coverage check of the article"):
        coverage = art.doc().coverage()
    for _round in range(1, args.rounds + 1):
        if coverage >= art.p.target:
            break
        with timed("2 find hard sentences"):
            flat = [(pi, si, s) for pi, ss in enumerate(art.sents) for si, s in enumerate(ss)]
            unc = art.uncovered_words_many([s for _, _, s in flat], keep)
            todo = sorted(((len(w), pi, si) for (pi, si, _), w in zip(flat, unc) if w), key=lambda x: -x[0])
        with timed("2a generate paraphrases (CTranslate2, batched)"):
            all_cands = pivot.paraphrase_batch([art.sents[pi][si] for _, pi, si in todo])
        for (n_cur, pi, si), cands in zip(todo, all_cands):
            if coverage >= art.p.target:
                break
            cur = art.sents[pi][si]
            cands = [" ".join(c.split()) for c in cands]
            funnel["candidates"] += len(cands)
            kept_cands = [c for c in cands if c != cur and 0.6 * len(cur) <= len(c) <= 1.8 * len(cur)]
            funnel["1 degenerate"] += len(cands) - len(kept_cands)
            cands = kept_cands
            with timed("2b gate: coverage gain (batched parse)"):
                gains = [n_cur - len(w) for w in art.uncovered_words_many(cands, keep, context=cur)] if cands else []
            survivors = []
            for cand, gain in zip(cands, gains):
                if gain <= 0:
                    funnel["3 no coverage gain"] += 1
                    continue
                with timed("2b gate: facts/roles"):
                    bad = review.fact_issues(res.nlp, cur, cand)[0]
                if bad:
                    funnel["2 facts/roles"] += 1
                    continue
                if art.p.keep_meaning_adverbs:
                    with timed("2b gate: meaning adverbs kept"):
                        bad = pipeline.lost_meaning_adverbs(res, cur, cand)
                    if bad:
                        funnel["2b meaning adverb lost"] += 1
                        continue
                with timed("2b gate: anchoring"):
                    bad = anchor.unanchored(res, cur, cand)
                if bad:
                    funnel["4 unanchored noun"] += 1
                    continue
                with timed("2b gate: German sanity"):
                    bad = checks.german_sanity(res, cur, cand)
                if bad:
                    funnel["5a German sanity"] += 1
                    continue
                with timed("2b gate: agreement"):
                    bad = agreement.new_agreement_errors(res.nlp, cur, cand)
                if bad:
                    funnel["5b agreement"] += 1
                    continue
                with timed("2b gate: n-gram fit"):
                    fit = res.ngram.compare(lm_words(cur), lm_words(cand))
                if fit is not None and fit < args.ngram_min:
                    funnel["6 n-gram fit"] += 1
                    continue
                survivors.append((gain, fit or 0.0, cand))
            accepted, evaluated, best = None, 0, None
            for gain, fit, cand in sorted(survivors, key=lambda x: (-x[0], -x[1])):   # best first, lazily
                evaluated += 1
                with timed("2c gate: LanguageTool"):
                    bad = checks.new_grammar_errors(cur, cand, strict=True)
                if bad:
                    funnel["7 grammar"] += 1
                    continue
                with timed("2c gate: Apple Translation (independent)"):
                    o_en, c_en = apple.translate([cur, cand])
                with timed("2c gate: NLI both ways"):
                    kept, supported = nli(c_en, o_en), nli(o_en, c_en)
                if (min(kept["entail"], supported["entail"]) < args.entail_min
                        or max(kept["contra"], supported["contra"]) >= 0.5):
                    funnel["8 claims (NLI)"] += 1
                    continue
                if not args.exhaustive:
                    accepted = (cand, gain)
                    break
                score = gain * 10 + min(kept["entail"], supported["entail"]) + 0.2 * fit
                if best is None or score > best[0]:
                    best = (score, cand, gain)
            if args.exhaustive and best:
                accepted = (best[1], best[2])
            funnel["9 skipped (a better one passed)"] += len(survivors) - evaluated
            if accepted:
                art.sents[pi][si] = accepted[0]
                funnel["sentences changed"] += 1
                log.append({"para": pi + 1, "before": cur, "after": accepted[0], "gain": accepted[1]})
                with timed("2 coverage check of the article"):
                    coverage = art.doc().coverage()
            else:
                funnel["sentences unchanged"] += 1
    TIMES["2 round trip (whole stage)"] += time.perf_counter() - t2
    if args.generator.startswith("ollama:"):
        pivot.close()
        gen_calls = pivot.calls
    else:
        gen_calls = None
    final = art.paragraphs()
    with timed("2 coverage check of the article"):
        d2 = art.doc()
    print(f"stage 2: core → {d2.coverage():.3f}, {funnel['sentences changed']} sentences, "
          f"{TIMES['2 round trip (whole stage)']:.0f}s", flush=True)

    # -- stage 3: review -----------------------------------------------------------------
    STAGE[0] = "3"
    rev = []
    if args.review:   # off by default: stages 1–2 are gated already; on for LLM rewrites
        with timed("3 review (whole stage)"):
            rev = review.review(original, final, res, checker, nli)

    TIMES["total"] = time.perf_counter() - t_all
    (args.out / "final.txt").write_text("\n".join(final) + "\n", encoding="utf-8")
    (args.out / "accepted.json").write_text(json.dumps(log, indent=2, ensure_ascii=False), encoding="utf-8")
    (args.out / "review.json").write_text(json.dumps(rev, indent=2, ensure_ascii=False), encoding="utf-8")
    summary = {
        "words": sum(len(p.split()) for p in original),
        "settings": {"generator": args.generator, "exhaustive": args.exhaustive, "review": args.review},
        "core": {"start": m1["coverage_before"], "after_statistics": m1["coverage_after"],
                 "after_round_trip": round(d2.coverage(), 4)},
        "full": {"start": m1["coverage_full_before"], "after_statistics": m1["coverage_full_after"],
                 "after_round_trip": round(d2.coverage_full(), 4)},
        "statistics_edits": m1["edits"], "round_trip_sentences": funnel["sentences changed"],
        "review_pass": f"{sum(r['ok'] for r in rev)}/{len(rev)}" if rev else "skipped", "funnel": dict(funnel),
        **({"generator_calls": gen_calls} if gen_calls is not None else {}),
        "seconds": {k: round(v, 1) for k, v in sorted(TIMES.items())},
        "calls": dict(CALLS),
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
