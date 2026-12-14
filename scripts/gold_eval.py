"""Score the sentence gates against the hand-labelled gold set
(benchmarks/gold/sentence-pairs.jsonl, design §32).

    .venv/bin/python scripts/gold_eval.py               # all gates (LanguageTool on, macOS for Apple Translation)
    .venv/bin/python scripts/gold_eval.py --no-apple    # without the independent-translator meaning check

Each labelled (before, after) pair goes through the round trip's gates in
the pipeline's order (the coverage-gain gate is skipped: the question here
is whether a change is *right*, not whether it helps). A pair is rejected
by the first gate that fails; every failing gate is recorded too. Report:

- wrong pairs caught (recall), by first gate, and the ones that get through;
- good pairs passed (precision side), and which gate wrongly rejects them;
- borderline pairs, for information.

The gold set holds only changes someone read; the verdicts are in the file
with who labelled them. Add pairs as new changes get read (§32).
"""

from __future__ import annotations

import argparse
import collections
import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parent.parent
GOLD = ROOT / "benchmarks" / "gold" / "sentence-pairs.jsonl"


def gates(res, nli, apple, entail_min: float, ngram_min: float):
    from vocab98 import agreement, anchor, checks, pipeline, review
    from vocab98.ngram import words as lm_words

    def meaning(b, a):
        o_en, c_en = apple.translate([b, a])
        kept, supported = nli(c_en, o_en), nli(o_en, c_en)
        ok = (min(kept["entail"], supported["entail"]) >= entail_min
              and max(kept["contra"], supported["contra"]) < 0.5)
        return [] if ok else [f"entail {min(kept['entail'], supported['entail']):.2f}"]

    def fit(b, a):
        f = res.ngram.compare(lm_words(b), lm_words(a)) if res.ngram else None
        return [f"fit {f:.2f}"] if f is not None and f < ngram_min else []

    out = [
        ("facts/roles/hedges/mood", lambda b, a: review.fact_issues(res.nlp, b, a)[0]),
        ("meaning adverbs", lambda b, a: pipeline.lost_meaning_adverbs(res, b, a)),
        ("anchoring", lambda b, a: anchor.unanchored(res, b, a)),
        ("German sanity", lambda b, a: checks.german_sanity(res, b, a)),
        ("agreement", lambda b, a: agreement.new_agreement_errors(res.nlp, b, a)),
        ("n-gram fit", fit),
        ("LanguageTool", lambda b, a: checks.new_grammar_errors(b, a, strict=True)),
    ]
    if apple is not None:
        out.append(("meaning both ways", meaning))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-apple", action="store_true", help="skip the Apple Translation + NLI gate")
    ap.add_argument("--entail-min", type=float, default=0.5)
    ap.add_argument("--ngram-min", type=float, default=-1.0)
    ap.add_argument("--out", type=pathlib.Path, help="write per-pair results (JSON)")
    args = ap.parse_args()
    from vocab98 import resources, review

    res = resources.load()
    nli = apple = None
    if not args.no_apple:
        nli = review.NLI()
        from vocab98.apple import AppleTranslate
        apple = AppleTranslate()
    gs = gates(res, nli, apple, args.entail_min, args.ngram_min)
    rows = [json.loads(line) for line in GOLD.read_text(encoding="utf-8").splitlines() if line.strip()]
    results = []
    for r in rows:
        failed = {}
        for name, gate in gs:
            issues = gate(r["before"], r["after"])
            if issues:
                failed[name] = [str(i) for i in issues][:3]
        first = next((name for name, _ in gs if name in failed), None)
        results.append({**{k: r[k] for k in ("id", "verdict", "stage", "issue")}, "rejected_by": first,
                        "failed": failed})

    def show(verdict):
        sel = [x for x in results if x["verdict"] == verdict]
        rej = [x for x in sel if x["rejected_by"]]
        return sel, rej

    lines = [f"# Gold set: {len(rows)} labelled pairs", ""]
    wrong, caught = show("wrong")
    good, rejected = show("good")
    border, border_rej = show("borderline")
    lines += [f"- **Wrong changes caught: {len(caught)}/{len(wrong)}** "
              f"({len(caught) / max(len(wrong), 1):.0%})",
              f"- **Good changes passed: {len(good) - len(rejected)}/{len(good)}** "
              f"({(len(good) - len(rejected)) / max(len(good), 1):.0%})",
              f"- Borderline rejected: {len(border_rej)}/{len(border)}", "",
              "| Gate (first to fail) | Wrong caught | Good rejected |", "|---|---|---|"]
    c_w = collections.Counter(x["rejected_by"] for x in caught)
    c_g = collections.Counter(x["rejected_by"] for x in rejected)
    for name, _ in gs:
        lines.append(f"| {name} | {c_w.get(name, 0)} | {c_g.get(name, 0)} |")
    lines += ["", "**Wrong changes that get through:**", ""]
    lines += [f"- `{x['id']}` ({x['stage']}): {x['issue']}" for x in wrong if not x["rejected_by"]] or ["- none"]
    lines += ["", "**Good changes rejected:**", ""]
    lines += [f"- `{x['id']}` ({x['stage']}): {x['rejected_by']}: {x['failed'][x['rejected_by']]}"
              for x in rejected] or ["- none"]
    print("\n".join(lines))
    if args.out:
        args.out.write_text(json.dumps(results, indent=1, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
