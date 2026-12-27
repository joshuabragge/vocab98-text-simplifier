"""Sentence-level rewriting with Apple's on-device model, where the
statistical checks do the deciding (spec §20).

The model only proposes; the gates decide. Per sentence that still has
uncovered words (most first, until the article reaches the target):

  propose   applefm "rewrite" mode: greedy + 4 sampled answers, each a
            sentence and an explicit replacement list. Each answer gives two
            candidates: the model's sentence, and its replacement list
            applied by us to the current sentence.
  protect   numbers/dates become ZAHL1, ZAHL2 … before the model sees the
            sentence and are restored after (a candidate that loses or
            repeats one is dropped). Learning-budget words (§16) and roles
            are named as words to keep. Neighbouring sentences go along as
            read-only context; replacements already accepted elsewhere in
            the article are passed on (term memory) for consistent wording.
  gates     (in order, counted)
            1. not a no-op, not a copy of the original glued on, sane length
            2. placeholders restored exactly
            3. fact inventory (review.fact_issues): names, numbers, quoted
               terms, units, roles
            4. fewer uncovered words than the current sentence
            5. no new LanguageTool errors
            6. n-gram context fit (SLOR) not much worse
            7. claims both ways (local NLI on the English translation)
  accept    the passing candidate that removes the most uncovered words;
            none passes → the sentence stays as it is.

Phases: --phase all (default) proposes and checks in one process.
--phase propose loads only the LLM and writes proposals to --proposals;
--phase check loads only the checking models and runs the gates on them, so
the LLM and the checking models are never in memory together.

    .venv/bin/python scripts/apple_sentence.py data/texts/wiki-deutsche_bahn.txt --out data/applefm-sentence
"""

from __future__ import annotations

import argparse
import collections
import json
import pathlib
import re
import time

from vocab98 import agreement, checks, extra_checks, pipeline, readers, resources, review
from vocab98.article import Article
from vocab98.ngram import words as lm_words

NUM = re.compile(r"\d+(?:[.,]\d+)*")

INSTRUCTIONS = (
    "You simplify one German sentence for a language learner. Replace each listed difficult word "
    "with a very common, simple German word or a short simple phrase, and fix the grammar around it. "
    "Keep every other word, every fact and the meaning. Keep words like ZAHL1, ZAHL2 exactly as they "
    "are. Never change names, numbers or job titles. Do not add information. Answer in German. "
    "First list in 'replacements' each difficult word and the simple word or phrase you use instead; "
    "then write the sentence with exactly those replacements.\n\n"
    # Two worked examples (§27 item 3), not from the benchmark texts.
    "Example 1\nSatz: Die Gemeinde beabsichtigt, das marode Hallenbad bis ZAHL1 zu sanieren.\n"
    "Schwierige Wörter: beabsichtigt, marode, sanieren\n"
    "replacements: beabsichtigt → plant; marode → kaputte; sanieren → reparieren\n"
    "sentence: Die Gemeinde plant, das kaputte Hallenbad bis ZAHL1 zu reparieren.\n\n"
    "Example 2\nSatz: Der Vorstandsvorsitzende erläuterte die Gründe für den Stellenabbau.\n"
    "Schwierige Wörter: erläuterte, Stellenabbau\nDiese Wörter unverändert lassen: Vorstandsvorsitzende\n"
    "replacements: erläuterte → erklärte; Stellenabbau → Abbau von Arbeitsplätzen\n"
    "sentence: Der Vorstandsvorsitzende erklärte die Gründe für den Abbau von Arbeitsplätzen."
)


def mask_numbers(text: str) -> tuple[str, dict[str, str]]:
    table: dict[str, str] = {}
    def sub(m):
        key = f"ZAHL{len(table) + 1}"
        table[key] = m.group(0)
        return key
    return NUM.sub(sub, text), table


def unmask(text: str, table: dict[str, str]) -> str | None:
    for key, value in table.items():
        if text.count(key) != 1:
            return None
        text = text.replace(key, value)
    return None if re.search(r"ZAHL\d", text) else text


def apply_replacements(sentence: str, reps: list[dict]) -> str:
    out = sentence
    for r in reps:
        o, s = (r.get("original") or "").strip(), (r.get("simple") or "").strip()
        if o and s and o != s and o in out:
            out = out.replace(o, s, 1)
    return out


def build_todo(art: Article, keep: set) -> list:
    todo = []
    for pi, ss in enumerate(art.sents):
        for si, s in enumerate(ss):
            w = art.uncovered_words(s, keep)
            if w:
                todo.append((len(w), pi, si, w))
    todo.sort(key=lambda x: -x[0])
    return todo


def build_prompt(pi: int, si: int, words: list[str], art: Article, keep: set,
                 memory: dict[str, str]) -> str:
    cur = art.sents[pi][si]
    flat = [s for ss in art.sents for s in ss]
    idx = sum(len(ss) for ss in art.sents[:pi]) + si
    prev = flat[idx - 1] if idx > 0 else ""
    nxt = flat[idx + 1] if idx + 1 < len(flat) else ""
    masked, _ = mask_numbers(cur)
    keep_here = sorted({t for t in re.findall(r"\w+", cur) if t in keep or t.lower() in {k.lower() for k in keep}}
                       | {w for w in re.findall(r"\w+", cur) if review.roles(w)})
    mem = [f"{o} → {s}" for o, s in memory.items() if o.lower() in cur.lower()]
    return (f"Vorheriger Satz (nur Kontext): {mask_numbers(prev)[0]}\n"
            f"Satz: {masked}\n"
            f"Nächster Satz (nur Kontext): {mask_numbers(nxt)[0]}\n"
            f"Schwierige Wörter: {', '.join(words)}\n"
            + (f"Diese Wörter unverändert lassen: {', '.join(keep_here)}\n" if keep_here else "")
            + (f"Schon verwendet, bitte genauso: {'; '.join(mem)}\n" if mem else ""))


def gate(answers: list[dict], *, cur: str, orig: str, art: Article, res, keep: set,
         args, checker, nli, funnel: collections.Counter):
    """Funnel the model's answers through the gates (shared by all phases).
    Returns the best passing candidate as (score, restored, reps, gain) or
    None."""
    masked, table = mask_numbers(cur)
    cands = []
    for a in answers:
        reps = a.get("replacements", [])
        if args.candidates == "sentence":
            texts = (a.get("sentence", ""),)
        elif args.candidates == "replacements":
            texts = (apply_replacements(masked, reps),)
        else:
            texts = (a.get("sentence", ""), apply_replacements(masked, reps))
        for text in texts:
            cands.append((text, reps))
    n_unknown_cur = len(art.uncovered_words(cur, keep))
    best, seen = None, set()
    for text, reps in cands:
        funnel["candidates"] += 1
        text = " ".join(text.split())
        if text in seen:
            funnel["duplicate"] += 1
            continue
        seen.add(text)
        # 1. degenerate
        if (text == masked or not (0.6 * len(masked) <= len(text) <= 2.0 * len(masked))
                or (orig in text and text != orig)):
            funnel["1 degenerate"] += 1
            continue
        # 2. placeholders
        restored = unmask(text, table)
        if restored is None:
            funnel["2 placeholders"] += 1
            continue
        # 3. facts and roles
        f, _ = review.fact_issues(res.nlp, orig, restored)
        if f:
            funnel["3 facts/roles"] += 1
            continue
        if art.p.keep_meaning_adverbs and pipeline.lost_meaning_adverbs(res, orig, restored):
            funnel["3b meaning adverb lost"] += 1
            continue
        # 4. coverage gain
        gain = n_unknown_cur - len(art.uncovered_words(restored, keep, context=cur))
        if gain <= 0:
            funnel["4 no coverage gain"] += 1
            continue
        # 5. grammar: every LanguageTool category (only new errors
        # count), plus deterministic checks on the German itself
        if checks.german_sanity(res, orig, restored):
            funnel["5a German sanity"] += 1
            continue
        if checks.new_grammar_errors(orig, restored, strict=True):
            funnel["5b grammar"] += 1
            continue
        if agreement.new_agreement_errors(res.nlp, orig, restored):
            funnel["5c agreement"] += 1
            continue
        extra = getattr(args, "extra_gates", "") or ""
        if "form" in extra.split(",") and extra_checks.form_issues(res.nlp, orig, restored):
            funnel["5d form"] += 1
            continue
        if "sense" in extra.split(",") and extra_checks.sense_issues(res, res.nlp, checker.mt.translate([orig])[0], orig, restored):
            funnel["5e sense"] += 1
            continue
        # 6. n-gram context fit
        fit = res.ngram.compare(lm_words(cur), lm_words(restored)) if res.ngram else 0.0
        if fit is not None and fit < args.ngram_min:
            funnel["6 n-gram fit"] += 1
            continue
        # 7. claims both ways
        o_en, c_en = checker.mt.translate([orig, restored])
        kept, supported = nli(c_en, o_en), nli(o_en, c_en)
        if (min(kept["entail"], supported["entail"]) < args.entail_min
                or max(kept["contra"], supported["contra"]) >= 0.5):
            funnel["7 claims (NLI)"] += 1
            continue
        funnel["passed"] += 1
        score = gain * 10 + min(kept["entail"], supported["entail"]) + 0.2 * (fit or 0)
        if best is None or score > best[0]:
            best = (score, restored, reps, gain)
    return best


def accept(best, pi: int, si: int, cur: str, art: Article, memory: dict[str, str],
           accepted_log: list, funnel: collections.Counter) -> None:
    """Shared accept logic: put the winning candidate in the article and
    update the term memory."""
    _, text, reps, gain = best
    art.sents[pi][si] = text
    funnel["sentences changed"] += 1
    for r in reps:
        o, s = (r.get("original") or "").strip(), (r.get("simple") or "").strip()
        if o and s and o != s and o not in text:
            memory[o] = s
    accepted_log.append({"para": pi + 1, "before": cur, "after": text, "gain": gain})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("original", type=pathlib.Path)
    ap.add_argument("--reader", help="a Lichtung export (.json), a word list (.txt) or A2/B1/B2; default data/de.json if present, else B1")
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--samples", type=int, default=4)
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--entail-min", type=float, default=0.5)
    ap.add_argument("--ngram-min", type=float, default=-1.0)
    ap.add_argument("--llm", default="apple", help="apple | ollama:<model>")
    ap.add_argument("--phase", choices=("all", "propose", "check"), default="all")
    ap.add_argument("--candidates", choices=("both", "sentence", "replacements"), default="both",
                    help="which candidates to check: the model's sentence, apply_replacements(masked, reps) or both")
    ap.add_argument("--extra-gates", default="",
                    help="comma-separated extra gates (form, sense) run after the agreement gate")

    ap.add_argument("--proposals", type=pathlib.Path,
                    help="proposals file (required unless --phase all)")
    ap.add_argument("--review", action="store_true",
                    help="run the end-of-run review and write review.json")
    args = ap.parse_args()
    if args.phase != "all" and args.proposals is None:
        ap.error("--proposals is required unless --phase all")
    if args.extra_gates:
        bad = set(args.extra_gates.split(",")) - {"form", "sense"}
        if bad:
            ap.error(f"--extra-gates: unknown gate(s) {sorted(bad)}; allowed: form, sense")
    args.out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    res = resources.load()
    reader = readers.load(res, args.reader)
    from vocab98.ollama import make
    checker, nli, fm = (checks.Checker(), review.NLI(), None) if args.phase == "check" \
        else (None, None, make(args.llm)) if args.phase == "propose" \
        else (checks.Checker(), review.NLI(), make(args.llm))
    original = [ln for ln in args.original.read_text(encoding="utf-8").splitlines() if ln.strip()]
    art = Article(res, reader, original)
    orig_sents = [list(s) for s in art.sents]

    d0 = art.doc()
    keep = set(pipeline.choose_protected(d0))        # learning budget (§16)
    cov0, full0 = d0.coverage(), d0.coverage_full()
    print(f"start: core {cov0:.3f} full {full0:.3f}; keep {sorted(keep)}", flush=True)

    funnel = collections.Counter()
    memory: dict[str, str] = {}
    accepted_log = []

    if args.phase == "propose":
        proposals = []
        for _, pi, si, words in build_todo(art, keep):
            prompt = build_prompt(pi, si, words, art, keep, memory)
            answers = fm.rewrites(INSTRUCTIONS, prompt, args.samples)
            proposals.append({"pi": pi, "si": si, "sentence": art.sents[pi][si],
                              "words": words, "answers": answers})
        args.proposals.write_text(json.dumps(proposals, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"{len(proposals)} proposals; {fm.calls} model calls, {fm.seconds:.0f}s", flush=True)
        return

    if args.phase == "check":
        proposals = json.loads(args.proposals.read_text(encoding="utf-8"))
        for item in proposals:
            if art.doc().coverage() >= art.p.target:
                break
            pi, si = item["pi"], item["si"]
            assert art.sents[pi][si] == item["sentence"]
            cur, orig = art.sents[pi][si], orig_sents[pi][si]
            answers = item["answers"][:1] if args.samples == 0 else item["answers"]
            best = gate(answers, cur=cur, orig=orig, art=art, res=res, keep=keep,
                        args=args, checker=checker, nli=nli, funnel=funnel)
            if best:
                accept(best, pi, si, cur, art, memory, accepted_log, funnel)
            else:
                funnel["sentences unchanged"] += 1
        d = art.doc()
        print(f"checked: core {d.coverage():.3f} full {d.coverage_full():.3f}", flush=True)
    else:  # phase all, as before
        for rnd in range(1, args.rounds + 1):
            todo = build_todo(art, keep)
            for _, pi, si, words in todo:
                if art.doc().coverage() >= art.p.target:
                    break
                cur, orig = art.sents[pi][si], orig_sents[pi][si]
                prompt = build_prompt(pi, si, words, art, keep, memory)
                answers = fm.rewrites(INSTRUCTIONS, prompt, args.samples)
                best = gate(answers, cur=cur, orig=orig, art=art, res=res, keep=keep,
                            args=args, checker=checker, nli=nli, funnel=funnel)
                if best:
                    accept(best, pi, si, cur, art, memory, accepted_log, funnel)
                else:
                    funnel["sentences unchanged"] += 1
            d = art.doc()
            print(f"round {rnd}: core {d.coverage():.3f} full {d.coverage_full():.3f}; "
                  f"{fm.calls} model calls, {fm.seconds:.0f}s", flush=True)
            if d.coverage() >= art.p.target:
                break

    final = art.paragraphs()
    (args.out / "final.txt").write_text("\n".join(final) + "\n", encoding="utf-8")
    d = art.doc()
    if args.review:
        rev = review.review(original, final, res, checker, nli)
        (args.out / "review.json").write_text(json.dumps(rev, indent=2, ensure_ascii=False), encoding="utf-8")
        review_pass, paragraphs = sum(r["ok"] for r in rev), len(rev)
    else:
        review_pass, paragraphs = "skipped", None
    (args.out / "accepted.json").write_text(json.dumps(accepted_log, indent=2, ensure_ascii=False), encoding="utf-8")
    summary = {
        "core": [round(cov0, 4), round(d.coverage(), 4)], "full": [round(full0, 4), round(d.coverage_full(), 4)],
        "review_pass": review_pass, "paragraphs": paragraphs,
        "funnel": dict(funnel), "memory": memory, "keep": sorted(keep),
        "model_calls": fm.calls if fm else None, "model_answers": fm.answers if fm else None,
        "model_errors": fm.errors if fm else None,
        "model_seconds": round(fm.seconds) if fm else None, "total_seconds": round(time.time() - t0),
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
