"""Run the phase 1 grid: texts × readers × modes, and write the reports.

    .venv/bin/python scripts/lab.py                       # every text in data/texts, A2/B1/B2
    .venv/bin/python scripts/lab.py --texts wiki-deutsche_bahn --readers B1
    .venv/bin/python scripts/lab.py --vocab data/de.json  # add your own Lichtung export
    .venv/bin/python scripts/lab.py --set target=0.95 --set chrf_min=60

Modes: "none" (coverage only), "gloss-only" (glosses to reach the target,
no edits) and "pipeline" (protect, substitute, delete, cheap checks). Both
baselines come out of every pipeline run's metrics, so only the pipeline
is executed.

Output: data/runs/<stamp>/report.md (counts, safe to share),
report.json, and edits-<text>-<reader>.md (contains the text).
"""

from __future__ import annotations

import argparse
import collections
import dataclasses
import datetime
import json
import pathlib
import statistics
import time

from vocab98 import checks, paths, pipeline, readers, resources

DATA = paths.DATA


def parse_set(items: list[str]) -> dict:
    out = {}
    fields = {f.name: f.type for f in dataclasses.fields(pipeline.Params)}
    for item in items:
        k, v = item.split("=", 1)
        if k not in fields:
            raise SystemExit(f"unknown parameter {k}")
        t = fields[k]
        out[k] = (v.lower() in ("1", "true", "yes")) if t in (bool, "bool") else type(
            getattr(pipeline.Params(), k))(v)
    return out


def pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def write_edits(path: pathlib.Path, text: str, rd: str, r: pipeline.Result) -> None:
    lines = [f"# Edits: {text} · {rd}", ""]
    m = r.metrics
    lines += [f"Coverage {pct(m['coverage_before'])} → {pct(m['coverage_after'])} "
              f"(with glosses {pct(m['coverage_after_with_glosses'])}). "
              f"Protected: {', '.join(r.protected) or 'none'}.", ""]
    lines += ["## Accepted edits", "", "| Kind | Word → new | Before | After | EN before | EN after | chrF | cos |",
              "|---|---|---|---|---|---|---|---|"]
    for e in r.edits:
        lines.append(f"| {e['kind']} | {e['key']} → {e['new'] or '∅'} | {e['before']} | {e['after']} | "
                     f"{e['en_before']} | {e['en_after']} | {e['chrf']} | {e['cos']} |")
    lines += ["", "## Rejected attempts (meaning or grammar)", "",
              "| Kind | Word → new | Reason | After | EN after | chrF | cos | span (removed → added, cos) | grammar |",
              "|---|---|---|---|---|---|---|---|---|"]
    for a in r.attempts:
        if a["accepted"]:
            continue
        lines.append(f"| {a['kind']} | {a['key']} → {a['new'] or '∅'} | {a['reason']} | {a['after']} | "
                     f"{a['en_after']} | {a['chrf']} | {a['cos']} | {a['span_removed']} → {a['span_added']}, {a['span_cos']} | "
                     f"{' '.join(a['grammar_new'])} |")
    trim = r.metrics.get("trim") or {}
    if trim.get("trimmed_text"):
        lines += ["", f"## Trimmed sentences (§31): {trim['trimmed_sentences']}, "
                      f"{trim['trimmed_words_share']:.1%} of words, {trim['trimmed_importance']:.1%} of importance, "
                      f"coverage {trim['coverage_before_trim']:.1%} → {trim['coverage_after_trim']:.1%}", ""]
        lines += [f"- {t}" for t in trim["trimmed_text"]]
    lines += ["", "## Lemma outcomes", ""]
    for k, v in sorted(r.outcomes.items(), key=lambda kv: (kv[1], kv[0])):
        lines.append(f"- {k}: {v}")
    lines += ["", "## Text after", ""] + [p + "\n" for p in r.paragraphs_after]
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--texts", nargs="*")
    ap.add_argument("--readers", nargs="*", default=["A2", "B1", "B2"])
    ap.add_argument("--vocab", type=pathlib.Path, help="your vocabulary: a Lichtung export (.json) or a word list (.txt, one known word per line)")
    # Default 3: the maintainer finds LingQ level 3+ words reliably known in
    # practice (2026-12-13). 5 and 4 remain as comparison runs.
    ap.add_argument("--known-min-level", type=int, nargs="*", default=[3],
                    help="LingQ level counted known: 3 (default), 4, 5 = Known only (several = one reader each)")
    ap.add_argument("--no-vocab-lemmas", action="store_true",
                    help="match the export by surface form only")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--set", action="append", default=[])
    ap.add_argument("--label", default="")
    ap.add_argument("--llm", choices=["apple"], help="propose replacement words with Apple's on-device model (§21)")
    ap.add_argument("--choose", metavar="MODEL", help="a model picks among the vetted swap candidates, or none "
                    "(apple | ollama:<model>, §30)")
    args = ap.parse_args()

    params = pipeline.Params(**parse_set(args.set))
    t0 = time.time()
    res = resources.load()
    checker = checks.Checker()
    rds = [readers.simulate(res.lemma_zipf, lv, args.seed) for lv in args.readers]
    if args.vocab:
        for lv in args.known_min_level:
            rds.append(readers.load(res, str(args.vocab), lv, lemmas=not args.no_vocab_lemmas))
    texts = sorted((DATA / "texts").glob("*.txt"))
    if args.texts:
        texts = [p for p in texts if p.stem in args.texts]

    proposer = None
    chooser = None
    if args.choose:
        from vocab98.choose import Chooser
        from vocab98.ollama import make
        chooser = Chooser(make(args.choose))
        params.llm_choose = True
    if args.llm == "apple":
        from vocab98 import propose
        proposer = propose.Proposer(res)
        params.llm_candidates = True
    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S") + (f"-{args.label}" if args.label else "")
    out = DATA / "runs" / stamp
    out.mkdir(parents=True)
    rows = []
    for tp in texts:
        paras = [ln for ln in tp.read_text(encoding="utf-8").splitlines() if ln.strip()]
        for rd in rds:
            r = pipeline.run(res, checker, paras, rd, params, proposer=proposer, chooser=chooser)
            rows.append({"text": tp.stem, **r.metrics})
            (out / f"metrics-{tp.stem}-{rd.name}.json").write_text(
                json.dumps(rows[-1], indent=2, ensure_ascii=False), encoding="utf-8")
            write_edits(out / f"edits-{tp.stem}-{rd.name}.md", tp.stem, rd.name, r)
            with open(out / f"attempts-{tp.stem}-{rd.name}.jsonl", "w", encoding="utf-8") as f:
                for a in r.attempts:
                    f.write(json.dumps(a, ensure_ascii=False) + "\n")
            # machine-readable edit log and lemma outcomes (scripts/gate_report.py compares them)
            with open(out / f"edits-{tp.stem}-{rd.name}.jsonl", "w", encoding="utf-8") as f:
                for e in r.edits:
                    f.write(json.dumps(e, ensure_ascii=False) + "\n")
            (out / f"outcomes-{tp.stem}-{rd.name}.json").write_text(
                json.dumps(r.outcomes, ensure_ascii=False, sort_keys=True), encoding="utf-8")
            m = r.metrics
            print(f"{tp.stem:34} {rd.name:7} {pct(m['coverage_before']):>6} → {pct(m['coverage_after']):>6}"
                  f"  edits {sum(m['edits'].values()):3}  glosses {m['glosses_needed_gloss_only']:3} → "
                  f"{m['glosses_needed_after']:3}", flush=True)

    report = {"params": dataclasses.asdict(params), "readers": {r.name: r.theta for r in rds},
              "mt_sentences": checker.mt.calls, "seconds": round(time.time() - t0), "runs": rows}
    (out / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    md = [f"# Simplify lab run {stamp}", "",
          f"Target {pct(params.target)}, compress `{params.compress}`. Params: `{json.dumps(dataclasses.asdict(params))}`", "",
          "| Text | Reader | Tokens (after) | Before | After (text) | After + glosses | Full: before → after | Edits (syn/head/del/freq/llm) | Changed | "
          "Kept | Importance kept | Names/numbers kept | Auto-glossed nouns | Glosses: gloss-only → after |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        e, c = r["edits"], r.get("compression") or {}
        md.append(f"| {r['text']} | {r['reader']} | {r['tokens_counted']} ({r['tokens_after']}) | "
                  f"{pct(r['coverage_before'])} | {pct(r['coverage_after'])} | {pct(r['coverage_after_with_glosses'])} | "
                  f"{pct(r['coverage_full_before'])} → {pct(r['coverage_full_after'])} | "
                  f"{e.get('synonym', 0)}/{e.get('head', 0)}/{e.get('delete', 0)}/{e.get('frequency', 0)}/{e.get('llm', 0)} | {pct(r['changed_share'])} | "
                  f"{pct(r['tokens_after'] / max(r['tokens_counted'], 1))} | {c.get('importance_kept', '–')} | "
                  f"{c.get('names_numbers_kept', '–')} | {r['auto_glossed_nouns']} | "
                  f"{r['glosses_needed_gloss_only']} → {r['glosses_needed_after']} (+{r.get('learning_glosses', 0)} to learn) |")
    md += ["", "## Unknown words left, and the cheap noun rules", "",
           "| Text | Reader | Unknown | Nouns | Terms (Zipf<3) | Cognates | Transparent cpd | Word family | "
           "If cognates known | If terms excluded | If transparent known | If nouns glossed once | If word families known |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        n = r["nouns"]
        md.append(f"| {r['text']} | {r['reader']} | {n['unknown_tokens']} | {n['unknown_nouns']} | "
                  f"{n['unknown_terms']} | {n['unknown_cognates']} | {n['unknown_transparent_compounds']} | {n['unknown_word_family']} | "
                  f"{pct(n['coverage_if_cognates_known'])} | {pct(n['coverage_if_terms_excluded'])} | "
                  f"{pct(n['coverage_if_transparent_compounds_known'])} | {pct(n['coverage_if_nouns_glossed_once'])} | "
                  f"{pct(n['coverage_if_word_families_known'])} |")
    md += ["", "## Pre-teaching: learn these first (D)", "",
           "Coverage after edits, then if the top 5 / 10 / 20 uncovered words were learned first.", "",
           "| Text | Reader | After edits | +5 | +10 | +20 | Top words (uncovered tokens) |",
           "|---|---|---|---|---|---|---|"]
    for r in rows:
        pt = r["preteach"]
        c = pt["coverage_if_learned"]
        top = ", ".join(f"{w['word']} ({w['uncovered']})" for w in pt["top"][:8])
        md.append(f"| {r['text']} | {r['reader']} | {pct(r['coverage_after'])} | {pct(c['5'])} | "
                  f"{pct(c['10'])} | {pct(c['20'])} | {top} |")
    for reader in sorted({r["reader"] for r in rows}):
        rr = [r for r in rows if r["reader"] == reader]
        total = collections.Counter()
        for r in rr:
            total.update(r["preteach"]["uncovered_counts"])
        for n in (10, 25):
            chosen = [w for w, _ in sorted(total.items(), key=lambda kv: (-kv[1], kv[0]))[:n]]
            cells = []
            for r in rr:
                uc, toks = r["preteach"]["uncovered_counts"], r["preteach"]["tokens"]
                gain = sum(uc.get(w, 0) for w in chosen) / max(toks, 1)
                cells.append(f"{r['text']} {pct(r['coverage_after'])} → {pct(r['coverage_after'] + gain)}")
            md += ["", f"**Queue list, {reader}, {n} words** (most uncovered tokens across all texts): "
                   f"{', '.join(chosen)}", "", "; ".join(cells)]
    md += ["", "## Where unknown lemmas ended up", "", "| Text | Reader | Outcomes |", "|---|---|---|"]
    for r in rows:
        md.append(f"| {r['text']} | {r['reader']} | "
                  f"{', '.join(f'{k} {v}' for k, v in sorted(r['lemma_outcomes'].items(), key=lambda kv: -kv[1]))} |")
    md += ["", "## Check results per attempt", "", "| Text | Reader | Reasons |", "|---|---|---|"]
    for r in rows:
        md.append(f"| {r['text']} | {r['reader']} | "
                  f"{', '.join(f'{k} {v}' for k, v in sorted(r['attempt_reasons'].items(), key=lambda kv: -kv[1]))} |")
    gains = [r["coverage_after"] - r["coverage_before"] for r in rows]
    md += ["", f"Mean coverage gain from edits: {100 * statistics.mean(gains):.2f} points. "
           f"MT sentences translated: {checker.mt.calls}. Run time {report['seconds']} s."]
    (out / "report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"\nreport: {out / 'report.md'}")


if __name__ == "__main__":
    main()
