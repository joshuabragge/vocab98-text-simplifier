"""Compare what counts as known under two settings, word by word.

For tuning the counting rules (cognates, word families, the frequency
floor, set-asides): runs only the analysis and the count, no edits, so it
takes seconds per text. For each text × reader it reports core and full
coverage under A and B, and every word whose status changed, with how often
it occurs and why (for cognates, the English word it was matched to).

    .venv/bin/python scripts/compare_settings.py --a legacy-cognates
    .venv/bin/python scripts/compare_settings.py --a cognate_context=false --readers B1 data/de.json
    .venv/bin/python scripts/compare_settings.py --a known_zipf_floor=0 --b known_zipf_floor=5 --out data/cmp.md

Settings are pipeline.Params fields (`name=value`) or presets:
legacy-cognates (pipeline.LEGACY_COGNATES). A and B default to the defaults.
The report lists the reader's *unknown* words that changed status, never
their known words.
"""

from __future__ import annotations

import argparse
import collections
import pathlib

from lab import parse_set

from vocab98 import paths, pipeline, readers, resources

PRESETS = {"legacy-cognates": {k: str(v) for k, v in pipeline.LEGACY_COGNATES.items()}}


def settings(items: list[str]) -> dict:
    flat = []
    for it in items:
        flat += [f"{k}={v}" for k, v in PRESETS[it].items()] if it in PRESETS else [it]
    return parse_set(flat)


def why(t) -> str:
    if t.cognate:
        return f"cognate ~ {t.cognate_gloss}"
    if t.cognate_unconfirmed:
        return f"looks like '{t.cognate_gloss}', translation didn't use it"
    if t.family_base:
        return f"family ← {t.family_base}"
    return ""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", nargs="*", default=[], help="settings A (name=value or a preset)")
    ap.add_argument("--b", nargs="*", default=[], help="settings B")
    ap.add_argument("--readers", nargs="*", default=[None], help=readers.READER_HELP + " (several allowed)")
    ap.add_argument("--texts", nargs="*", help="text names in data/texts (default all)")
    ap.add_argument("--out", type=pathlib.Path, help="also write the report here (markdown)")
    args = ap.parse_args()

    pa, pb = pipeline.Params(**settings(args.a)), pipeline.Params(**settings(args.b))
    res = resources.load()
    texts = sorted((paths.DATA / "texts").glob("*.txt"))
    if args.texts:
        texts = [t for t in texts if t.stem in args.texts]
    lines = [f"# Counting: A ({' '.join(args.a) or 'defaults'}) vs B ({' '.join(args.b) or 'defaults'})", ""]
    for spec in args.readers:
        reader = readers.load(res, spec)
        lines += [f"## Reader {reader.name}", "",
                  "| Text | Core A | Core B | Δ | Full A | Full B |", "|---|---|---|---|---|---|"]
        details, gained_all, lost_all = [], collections.Counter(), collections.Counter()
        for f in texts:
            paras = [ln for ln in f.read_text(encoding="utf-8").splitlines() if ln.strip()]
            da = pipeline.Doc(res, pipeline.analyse(res, paras, pa), reader, pa)
            db = pipeline.Doc(res, pipeline.analyse(res, paras, pb), reader, pb)
            lines.append(f"| {f.stem} | {da.coverage():.1%} | {db.coverage():.1%} | "
                         f"{100 * (db.coverage() - da.coverage()):+.1f} | {da.coverage_full():.1%} | "
                         f"{db.coverage_full():.1%} |")
            gained, lost, reason = collections.Counter(), collections.Counter(), {}
            for ta, tb in zip(da.toks, db.toks):
                if not (ta.counted or tb.counted):
                    continue
                ka = ta.counted and da.known(ta)
                kb = tb.counted and db.known(tb)
                if ka == kb:
                    continue
                (gained if kb else lost)[tb.key] += 1
                reason[tb.key] = why(tb) if kb else (why(tb) if tb.cognate_unconfirmed else
                                                     f"A: {why(ta)}; B: no spelling match" if ta.cognate else why(ta))
            gained_all.update(gained)
            lost_all.update(lost)
            if gained or lost:
                details.append(f"**{f.stem}**: B covers +{sum(gained.values())}, "
                               f"−{sum(lost.values())} tokens")
                details += [f"- + {k} ×{n} ({reason[k]})" for k, n in gained.most_common()]
                details += [f"- − {k} ×{n} ({reason[k]})" for k, n in lost.most_common()]
                details.append("")
        lines += ["", f"All texts: B covers {sum(gained_all.values())} more tokens "
                      f"({len(gained_all)} words) and {sum(lost_all.values())} fewer "
                      f"({len(lost_all)} words).", ""] + details
    report = "\n".join(lines)
    print(report)
    if args.out:
        args.out.write_text(report + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
