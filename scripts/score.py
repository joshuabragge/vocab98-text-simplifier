"""Score a German text against a reader's vocabulary (no text changes).

    .venv/bin/python scripts/score.py <file.txt> [--reader data/de.json | words.txt | B1]

Prints core and full coverage, how many words are still short of the 98%
target, and the uncovered words (most frequent first) with the paragraph
(line) they occur in. Reads the vocabulary itself; prints no known words.
"""

from __future__ import annotations

import argparse
import collections
import pathlib

from vocab98 import pipeline, readers, resources


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("text", type=pathlib.Path)
    ap.add_argument("--reader", help=readers.READER_HELP)
    args = ap.parse_args()
    path = args.text
    paras = [ln for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    res = resources.load()
    reader = readers.load(res, args.reader)
    p = pipeline.Params()
    d = pipeline.Doc(res, pipeline.analyse(res, paras, p), reader, p)
    n = len(d.counted())
    cov = d.coverage()
    short = max(0, round(p.target * n - cov * n))
    print(f"core coverage {100 * cov:.1f}%  (target {100 * p.target:.0f}%, {n} counted words, "
          f"about {short} more words to cover)")
    print(f"full coverage {100 * d.coverage_full():.1f}%  paragraphs {len(paras)}")
    unc = pipeline.uncovered_counts(d)
    where = collections.defaultdict(set)
    for t in d.counted():
        if t.key in unc:
            where[t.key].add(t.para + 1)
    print("uncovered words (count, paragraphs):")
    for k, c in sorted(unc.items(), key=lambda kv: (-kv[1], kv[0])):
        print(f"  {k} ×{c} (para {','.join(map(str, sorted(where[k])))})")


if __name__ == "__main__":
    main()
