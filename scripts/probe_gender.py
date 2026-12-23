"""Statistics plan WP10 probe: how many candidate nouns dropped for gender
would pass the gates if the article and adjective endings were changed?

    .venv/bin/python scripts/probe_gender.py --vocab data/de.json [--texts wiki-deutsche_bahn]

Counts only. Nothing is built into the pipeline: the probe runs the normal
statistics stage with default Params (plus log_all_gates) and only watches
`pipeline.inflect`. Whenever a candidate fails with "gender", it rewrites the
noun phrase in a probe-local way (noun form; definite article, dies-/jed-
words, ein-words and attributive adjective endings to the new gender;
im/am/zum/vom/beim/ins/ans/zur re-contracted) and sends that through
`pipeline.check` on a separate Checker, so the run's own decisions and
translations are untouched. Plural occurrences need only the noun: German
plural articles and endings don't depend on gender.

A rewrite with something the rules don't cover (a determiner they don't
know, a missing case) is counted as "no_rewrite", not guessed. A passing
candidate whose old gender is picked up later by a relative or personal
pronoun is flagged (the plan would reject those), by a crude check: a
relative pronoun right after the noun's comma, or er/sie/es-forms of the
old gender in the same or the next sentence.

Prints counts; the rewritten sentences go to data/labels/gender-probe.jsonl
(they hold words the reader knows).
"""

from __future__ import annotations

import argparse
import collections
import json
import pathlib

from vocab98 import checks, paths, pipeline, readers, resources

DEF = {"Masc": {"Nom": "der", "Acc": "den", "Dat": "dem", "Gen": "des"},
       "Fem": {"Nom": "die", "Acc": "die", "Dat": "der", "Gen": "der"},
       "Neut": {"Nom": "das", "Acc": "das", "Dat": "dem", "Gen": "des"}}
STRONG = {"Masc": {"Nom": "er", "Acc": "en", "Dat": "em", "Gen": "en"},
          "Fem": {"Nom": "e", "Acc": "e", "Dat": "er", "Gen": "er"},
          "Neut": {"Nom": "es", "Acc": "es", "Dat": "em", "Gen": "en"}}
DER_WORD = {"Masc": {"Nom": "er", "Acc": "en", "Dat": "em", "Gen": "es"},
            "Fem": {"Nom": "e", "Acc": "e", "Dat": "er", "Gen": "er"},
            "Neut": {"Nom": "es", "Acc": "es", "Dat": "em", "Gen": "es"}}
EIN_WORD = {"Masc": {"Nom": "", "Acc": "en", "Dat": "em", "Gen": "es"},
            "Fem": {"Nom": "e", "Acc": "e", "Dat": "er", "Gen": "er"},
            "Neut": {"Nom": "", "Acc": "", "Dat": "em", "Gen": "es"}}
MIXED = {"Masc": {"Nom": "er", "Acc": "en", "Dat": "en", "Gen": "en"},
         "Fem": {"Nom": "e", "Acc": "e", "Dat": "en", "Gen": "en"},
         "Neut": {"Nom": "es", "Acc": "es", "Dat": "en", "Gen": "en"}}
WEAK = {"Masc": {"Nom": "e", "Acc": "en", "Dat": "en", "Gen": "en"},
        "Fem": {"Nom": "e", "Acc": "e", "Dat": "en", "Gen": "en"},
        "Neut": {"Nom": "e", "Acc": "e", "Dat": "en", "Gen": "en"}}
EIN_STEMS = ("kein", "mein", "dein", "sein", "ein", "ihr", "unser")
DER_STEMS = ("dies", "jen", "jed", "welch", "manch", "solch")
# contracted preposition + article: (preposition, case)
APPRART = {"im": ("in", "Dat"), "am": ("an", "Dat"), "zum": ("zu", "Dat"), "zur": ("zu", "Dat"),
           "vom": ("von", "Dat"), "beim": ("bei", "Dat"), "ins": ("in", "Acc"), "ans": ("an", "Acc")}
CONTRACT = {("in", "dem"): "im", ("an", "dem"): "am", ("zu", "dem"): "zum", ("zu", "der"): "zur",
            ("von", "dem"): "vom", ("bei", "dem"): "beim", ("in", "das"): "ins", ("an", "das"): "ans"}
PRON = {"Masc": {"er", "ihn", "ihm"}, "Fem": {"sie", "ihr"}, "Neut": {"es"}}


def cap(like: str, s: str) -> str:
    return s[0].upper() + s[1:] if like[:1].isupper() else s


def rewrite(d: pipeline.Doc, t: pipeline.Tok, w: str, g1: str) -> tuple[dict[int, str] | None, str]:
    """The noun phrase of `t` with `w` (gender g1) in the noun's slot."""
    feats = pipeline._feats(t.morph)
    num, case = feats.get("Number"), feats.get("Case")
    form = pipeline._lookup(d.res, w, "NN", feats, ("Case", "Number"))
    if form is None and num == "Sing" and case != "Gen":
        form = w
    if form is None:
        return None, "no_form"
    ch = {t.idx: form}
    if num == "Plur":
        return ch, ""
    if num != "Sing" or case not in DEF["Masc"]:
        return None, "no_case"
    sent = d.by_sent[t.sent]
    pos = next(i for i, x in enumerate(sent) if x.idx == t.idx)
    article = None       # "def", "ein", "der" (dies-), or None: strong adjectives
    adjs = []
    j = pos - 1
    while j >= 0:
        x = sent[j]
        low = x.text.lower()
        if x.tag == "ADJA":
            adjs.append(x)
        elif x.tag in ("ADV", "ADJD", "CARD"):
            pass
        elif x.tag == "ART" and low in {v for g in DEF.values() for v in g.values()}:
            ch[x.idx], article = cap(x.text, DEF[g1][case]), "def"
            break
        elif x.tag in ("ART", "PPOSAT", "PIAT") and (stem := next((s for s in EIN_STEMS if low.startswith(s)), None)) \
                and low[len(stem):] in ("", "e", "en", "em", "er", "es"):
            if stem == "unser" and low not in ("unser", "unsere", "unseren", "unserem", "unserer", "unseres"):
                return None, "det_unknown"
            ch[x.idx], article = cap(x.text, stem + EIN_WORD[g1][case]), "ein"
            break
        elif x.tag in ("PDAT", "PIAT", "PWAT") and (stem := next((s for s in DER_STEMS if low.startswith(s)), None)) \
                and low[len(stem):] in ("e", "en", "em", "er", "es"):
            ch[x.idx], article = cap(x.text, stem + DER_WORD[g1][case]), "def"
            break
        elif x.tag == "APPRART" and low in APPRART:
            prep, c = APPRART[low]
            art = DEF[g1][c]
            ch[x.idx], article = cap(x.text, CONTRACT.get((prep, art), f"{prep} {art}")), "def"
            break
        elif x.tag in ("ART", "PDAT", "PIAT", "PPOSAT", "PWAT", "PRELAT"):
            return None, "det_unknown"
        else:
            break
        j -= 1
    table = WEAK if article == "def" else MIXED if article == "ein" else STRONG
    for a in adjs:
        stem = a.text
        for e in ("en", "em", "er", "es", "e"):
            if stem.lower().endswith(e) and len(stem) > len(e) + 1:
                stem = stem[: -len(e)]
                break
        else:
            return None, "adj_unknown"
        ch[a.idx] = stem + table[g1][case]
    return ch, ""


def back_reference(d: pipeline.Doc, t: pipeline.Tok, g0: str) -> bool:
    sent = d.by_sent[t.sent]
    pos = next(i for i, x in enumerate(sent) if x.idx == t.idx)
    nxt = sent[pos + 1: pos + 3]
    if len(nxt) == 2 and nxt[0].text == "," and nxt[1].tag == "PRELS":
        return True
    later = sent[pos + 1:] + list(d.by_sent.get(t.sent + 1, []))
    return any(x.tag == "PPER" and x.text.lower() in PRON[g0] for x in later)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--vocab", type=pathlib.Path, required=True)
    ap.add_argument("--level", type=int, default=3)
    ap.add_argument("--texts", nargs="*")
    ap.add_argument("--out", type=pathlib.Path, default=paths.DATA / "labels" / "gender-probe.jsonl")
    args = ap.parse_args()

    res = resources.load()
    checker, probe_checker = checks.Checker(), checks.Checker()
    reader = readers.load(res, str(args.vocab), args.level, lemmas=True)
    params = pipeline.Params(log_all_gates=True)
    texts = sorted((paths.DATA / "texts").glob("*.txt"))
    if args.texts:
        texts = [p for p in texts if p.stem in args.texts]

    rows: list[dict] = []
    seen: set[tuple[int, str]] = set()
    orig_inflect = pipeline.inflect
    current: dict = {}

    def hooked(d, t, w):
        ch, reason = orig_inflect(d, t, w)
        if reason != "gender" or (t.idx, w) in seen:
            return ch, reason
        seen.add((t.idx, w))
        g0 = d.res.gender.get(t.lemma) or pipeline._feats(t.morph).get("Gender")
        g1 = d.res.gender.get(w)
        row = {"text": current["text"], "key": t.key, "new": w, "g0": g0, "g1": g1, "sent": t.sent}
        if not g0 or not g1:
            row["status"] = "gender_unknown"
        else:
            nc, why = rewrite(d, t, w, g1)
            if nc is None:
                row["status"] = why
            else:
                kind = next((c[3] for c in pipeline.candidates(d, t)[0] if c[0] == w), "synonym")
                log: list = []
                ok = pipeline.check(d, probe_checker, kind, t.key, w, {t.sent: nc}, log)
                a = log[-1]
                row.update(status="checked", kind=kind, accepted=bool(ok), reason=a.reason, gates=a.gates,
                           before=a.before, after=a.after, en_before=a.en_before, en_after=a.en_after,
                           back_reference=back_reference(d, t, g0))
        rows.append(row)
        return ch, reason

    pipeline.inflect = hooked
    edited: dict[str, set[str]] = {}
    for tp in texts:
        current["text"] = tp.stem
        seen.clear()
        paras = [ln for ln in tp.read_text(encoding="utf-8").splitlines() if ln.strip()]
        r = pipeline.run(res, checker, paras, reader, params)
        edited[tp.stem] = {e["key"] for e in r.edits}
        print(f"{tp.stem:34} edits {len(r.edits):3}  gender-failed candidate occurrences "
              f"{sum(x['text'] == tp.stem for x in rows):3}", flush=True)
    pipeline.inflect = orig_inflect

    st = collections.Counter(x["status"] for x in rows)
    chk = [x for x in rows if x["status"] == "checked"]
    print(f"\ngender-failed (occurrence, candidate) pairs: {len(rows)}; lemmas {len({(x['text'], x['key']) for x in rows})}; "
          f"(lemma, candidate) pairs {len({(x['text'], x['key'], x['new']) for x in rows})}")
    print("status:", dict(st))
    print(f"checked {len(chk)}: pass all gates {sum(x['accepted'] for x in chk)}; first failure "
          f"{dict(collections.Counter(x['reason'] or 'accepted' for x in chk))}")
    fails = collections.Counter(g for x in chk for g, v in (x["gates"] or {}).items() if v is False)
    print("every gate's failures (log_all_gates):", dict(fails))
    # per lemma: a candidate that passes on every checked occurrence (full) or some (partial)
    by = collections.defaultdict(lambda: collections.defaultdict(list))
    for x in chk:
        by[(x["text"], x["key"])][x["new"]].append(x)
    full = part = new_full = new_part = flagged = new_tokens = 0
    for (text, key), cands in by.items():
        best = max((sum(o["accepted"] for o in occ), len(occ), c) for c, occ in cands.items())
        n_ok, n, c = best
        if not n_ok:
            continue
        fresh = key not in edited[text]
        full += n_ok == n
        part += 0 < n_ok < n
        new_full += fresh and n_ok == n
        new_part += fresh and 0 < n_ok < n
        new_tokens += n_ok if fresh else 0
        flagged += fresh and any(o["back_reference"] for o in cands[c] if o["accepted"])
    print(f"lemmas with a gender-swapped candidate that passes: {full} on every occurrence, {part} on some")
    print(f"  of which the run edited no other way: {new_full} full + {new_part} partial, "
          f"{new_tokens} occurrences; {flagged} of those lemmas flagged for a pronoun/relative back-reference")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        for x in rows:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
    print(f"rows written to {args.out.name} under data/labels/")


if __name__ == "__main__":
    main()
