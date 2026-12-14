"""Lemma frequencies from general (non-news) German, for the known-word floor.

The frequency pack and morph-de lemma Zipfs come from news, so newsy words
(vorsitzend, Konzern) look common. This counts word forms in Leipzig's web
and mixed corpora, maps each form to its most frequent lemma using the
morph-de table (forms it doesn't know count as their own lemma), and writes
lemma → Zipf. The floor then requires a word to be common in both.

    .venv/bin/python scripts/build/build_general.py --out data/general-zipf.json.gz \\
        data/raw/leipzig/deu-de_web_2021_1M.tar.gz data/raw/leipzig/deu_mixed-typical_2011_1M.tar.gz
"""

from __future__ import annotations

import argparse
import collections
import gzip
import json
import math
import pathlib
import re
import tarfile

WORD = re.compile(r"[^\W\d_]+(?:['’][^\W\d_]+)?")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("corpora", nargs="+", type=pathlib.Path)
    ap.add_argument("--morph", type=pathlib.Path, default=pathlib.Path("data/morph-de.json.gz"))
    ap.add_argument("--out", type=pathlib.Path, required=True)
    args = ap.parse_args()

    with gzip.open(args.morph, "rt", encoding="utf-8") as f:
        morph = json.load(f)
    by_form: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    for key, (form, n) in morph["forms"].items():
        lemma = key.split("|", 1)[0]
        by_form[form.lower()][lemma] += n
    form_lemma = {f: c.most_common(1)[0][0] for f, c in by_form.items()}

    counts: collections.Counter = collections.Counter()
    for corpus in args.corpora:
        with tarfile.open(corpus, "r:gz") as tar:
            member = next(m for m in tar.getmembers() if m.name.endswith("-sentences.txt"))
            fh = tar.extractfile(member)
            assert fh is not None
            for raw in fh:
                _, _, text = raw.decode("utf-8", "replace").rstrip("\n").partition("\t")
                counts.update(w.lower() for w in WORD.findall(text))
        print(f"done {corpus.name}", flush=True)
    total = sum(counts.values())
    lemmas: collections.Counter = collections.Counter()
    for form, n in counts.items():
        lemmas[form_lemma.get(form, form)] += n
    out = {"tokens": total, "corpora": [c.name for c in args.corpora],
           "zipf": {k.lower(): round(math.log10(v / total * 1e9), 3) for k, v in lemmas.items() if v >= 3}}
    with gzip.open(args.out, "wt", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False)
    print(f"{total} tokens, {len(out['zipf'])} lemmas")


if __name__ == "__main__":
    main()
