"""How far does cutting whole sentences get toward the target, and at what
cost? (design §26: the denominator lever.)

    .venv/bin/python scripts/trim_ceiling.py --readers data/de.json B1

For each text: greedily drop the sentence that raises core coverage most
(the first sentence always stays) until the target is reached, and report
the share of words and of sentence importance (TextRank centrality ×
paragraph-lead bonus, as in compress.py) that had to go. Then the same
with a cap: drop at most --cap of the words, least important per point of
coverage first, and report how far that gets. Coverage is the pipeline's
own (Doc.coverage, gloss-once included). No text is changed. The
pipeline's guarded version, for real output, is compress.trim_to_target (§31).
"""

from __future__ import annotations

import argparse

from vocab98 import compress, paths, pipeline, readers, resources


def trim(d, target: float, value, cap: float = 1.0) -> dict:
    sents = sorted(d.by_sent)
    imp, _ = compress.importance(d, sents)
    total_imp = sum(imp.values()) or 1.0
    words = {s: sum(1 for t in d.by_sent[s] if t.counted) for s in sents}
    n_words = sum(words.values()) or 1
    d.dropped_sents = set()
    start = cur = d.coverage()
    cut, lost = 0, 0.0
    while cur < target:
        best = None
        for s in sents[1:]:
            if s in d.dropped_sents or not words[s] or (cut + words[s]) / n_words > cap:
                continue
            d.dropped_sents.add(s)
            c = d.coverage()
            d.dropped_sents.discard(s)
            if c > cur:
                v = value(c - cur, imp[s] / total_imp)
                if best is None or v > best[0]:
                    best = (v, s, c)
        if best is None:
            break
        _, s, cur = best
        d.dropped_sents.add(s)
        cut += words[s]
        lost += imp[s] / total_imp
    out = {"start": start, "end": cur, "sentences_cut": len(d.dropped_sents), "sentences": len(sents),
           "words_cut": cut / n_words, "importance_cut": lost}
    d.dropped_sents = set()
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--readers", nargs="*", default=[None], help=readers.READER_HELP + " (several allowed)")
    ap.add_argument("--cap", type=float, default=0.15, help="most words a capped trim may cut")
    args = ap.parse_args()
    res = resources.load()
    p = pipeline.Params()
    for spec in args.readers:
        reader = readers.load(res, spec)
        print(f"\n## {reader.name}\n")
        print(f"| Text | Core | To {p.target:.0%}: words cut | importance cut | Cap {args.cap:.0%} of words: core "
              f"| importance cut |\n|---|---|---|---|---|---|")
        for f in sorted((paths.DATA / "texts").glob("*.txt")):
            paras = [ln for ln in f.read_text(encoding="utf-8").splitlines() if ln.strip()]
            d = pipeline.Doc(res, pipeline.analyse(res, paras, p), reader, p)
            full = trim(d, p.target, lambda gain, imp: gain)
            capped = trim(d, p.target, lambda gain, imp: gain / (imp + 1e-3), args.cap)
            print(f"| {f.stem} | {full['start']:.1%} | {full['words_cut']:.0%} ({full['sentences_cut']}/"
                  f"{full['sentences']} sentences) | {full['importance_cut']:.0%} | {capped['end']:.1%} "
                  f"| {capped['importance_cut']:.0%} |")


if __name__ == "__main__":
    main()
