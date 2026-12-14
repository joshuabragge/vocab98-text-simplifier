"""Rewrite a text toward the coverage target with Apple's on-device model
(FoundationModels via applefm/applefm), then review and fix (spec §19).

Same loop as the Haiku trial (§17–18), but local and paragraph by paragraph
(the on-device model has a small context window):
  1. up to --rounds rewrite rounds: every paragraph with uncovered words is
     rewritten, given only those words; score after each round; stop at
     the target.
  2. review.py on the result; flagged paragraphs go back with the notes and
     the original paragraph; review again.

    .venv/bin/python scripts/apple_rewrite.py data/texts/wiki-deutsche_bahn.txt --out data/applefm

Needs LanguageTool on :8081 for the review. Writes roundN.txt, fix.txt,
review JSON and a summary.json to --out.
"""

from __future__ import annotations

import argparse
import json
import pathlib

from vocab98 import checks, pipeline, readers, resources, review

REWRITE_INSTRUCTIONS = (
    "You simplify German text for a language learner. Rewrite the paragraph in simple, "
    "correct German: replace the listed difficult words with very common everyday German words "
    "or short simple phrases, and split long sentences if that helps. Keep every fact exactly: "
    "names, numbers, dates, roles and titles (for example 'Vorstand' and 'Vorsitzender' are "
    "different roles), and who did what. Do not add information and do not drop any sentence. "
    "Answer with only the rewritten paragraph, as one line of German text."
)
FIX_INSTRUCTIONS = (
    "You correct a simplified German paragraph so that it says exactly what the original says. "
    "A reviewer listed problems. Fix each one using simple German, keep the rest as it is, keep "
    "names, numbers and roles exactly, and add nothing that is not in the original. Answer with "
    "only the corrected paragraph, as one line of German text."
)


def clean(text: str | None, before: str) -> str:
    """One line, no wrapper chatter; fall back to `before` if the answer
    is empty or wildly off in length."""
    if not text:
        return before
    text = " ".join(text.replace("\r", " ").split())
    for prefix in ("Hier ist", "Here is", "Umgeschriebener Absatz:", "Absatz:"):
        if text.startswith(prefix) and ":" in text[:60]:
            text = text.split(":", 1)[1].strip()
    text = text.strip("\"„“ ")
    if not (0.5 * len(before) <= len(text) <= 2.5 * len(before)):
        return before
    return text


def uncovered_by_para(d) -> dict[int, list[str]]:
    unc = set(pipeline.uncovered_counts(d))
    out: dict[int, list[str]] = {}
    for t in d.counted():
        if t.key in unc:
            words = out.setdefault(t.para, [])
            if t.text not in words:
                words.append(t.text)
    return out


def score(res, reader, paras):
    p = pipeline.Params()
    d = pipeline.Doc(res, pipeline.analyse(res, paras, p), reader, p)
    return d, round(d.coverage(), 4), round(d.coverage_full(), 4)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("original", type=pathlib.Path)
    ap.add_argument("--reader", help="a Lichtung export (.json), a word list (.txt) or A2/B1/B2; default data/de.json if present, else B1")
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--llm", default="apple", help="apple | ollama:<model>")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    res = resources.load()
    reader = readers.load(res, args.reader)
    if args.llm == "apple":
        from vocab98.apple import AppleFM
        fm = AppleFM()
    else:
        from vocab98.ollama import make
        fm = make(args.llm)
    original = [ln for ln in args.original.read_text(encoding="utf-8").splitlines() if ln.strip()]
    paras = list(original)
    summary = {"rounds": []}
    d, cov, full = score(res, reader, paras)
    summary["rounds"].append({"round": 0, "core": cov, "full": full})
    print(f"round 0: core {cov:.3f} full {full:.3f}", flush=True)

    for rnd in range(1, args.rounds + 1):
        if cov >= pipeline.Params().target:
            break
        todo = uncovered_by_para(d)
        changed = 0
        for i, words in sorted(todo.items()):
            prompt = f"Absatz:\n{paras[i]}\n\nSchwierige Wörter, die ersetzt werden sollen: {', '.join(words)}"
            new = clean(fm.ask(REWRITE_INSTRUCTIONS, prompt), paras[i])
            changed += new != paras[i]
            paras[i] = new
        (args.out / f"round{rnd}.txt").write_text("\n".join(paras) + "\n", encoding="utf-8")
        d, cov, full = score(res, reader, paras)
        summary["rounds"].append({"round": rnd, "core": cov, "full": full, "paragraphs_rewritten": changed})
        print(f"round {rnd}: core {cov:.3f} full {full:.3f} ({changed} paragraphs rewritten)", flush=True)

    checker = checks.Checker()
    nli = review.NLI()
    rev = review.review(original, paras, res, checker, nli)
    (args.out / "review-before-fix.json").write_text(json.dumps(rev, indent=2, ensure_ascii=False), encoding="utf-8")
    summary["review_before_fix"] = sum(r["ok"] for r in rev)
    print(f"review: {summary['review_before_fix']}/{len(rev)} paragraphs pass", flush=True)

    fixed = 0
    for r in rev:
        if r["ok"]:
            continue
        i = r["para"] - 1
        notes = "\n".join(f"- {x}" for x in r["facts"] + r["claims"] + [f"grammar: {g}" for g in r["grammar"]])
        prompt = (f"Original:\n{original[i]}\n\nVereinfachte Fassung:\n{paras[i]}\n\n"
                  f"Probleme laut Prüfer:\n{notes}")
        new = clean(fm.ask(FIX_INSTRUCTIONS, prompt), paras[i])
        fixed += new != paras[i]
        paras[i] = new
    (args.out / "fix.txt").write_text("\n".join(paras) + "\n", encoding="utf-8")
    d, cov, full = score(res, reader, paras)
    rev2 = review.review(original, paras, res, checker, nli)
    (args.out / "review-after-fix.json").write_text(json.dumps(rev2, indent=2, ensure_ascii=False), encoding="utf-8")
    summary.update({"after_fix": {"core": cov, "full": full, "paragraphs_fixed": fixed,
                                  "review_pass": sum(r["ok"] for r in rev2)},
                    "model_calls": fm.calls, "model_errors": fm.errors, "model_seconds": round(fm.seconds)})
    print(f"after fix: core {cov:.3f} full {full:.3f}, review {summary['after_fix']['review_pass']}/{len(rev2)} pass "
          f"({fixed} paragraphs changed); {fm.calls} model calls, {fm.errors} errors, {fm.seconds:.0f}s in the model",
          flush=True)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
