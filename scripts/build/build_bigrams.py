"""Count adjacent word pairs in the Leipzig news corpus (collocation check).

Lowercased word forms, pairs seen at least --min times, stored in SQLite so
the lab can look up a few pairs per edit without loading them all.

    .venv/bin/python scripts/build/build_bigrams.py --corpus <deu_news_2024_1M.tar.gz> --out data/bigrams-de.sqlite
"""

from __future__ import annotations

import argparse
import collections
import re
import sqlite3
import tarfile

WORD = re.compile(r"[^\W\d_]+(?:['’][^\W\d_]+)?")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--min", type=int, default=2)
    args = ap.parse_args()

    counts: collections.Counter = collections.Counter()
    unigrams: collections.Counter = collections.Counter()
    with tarfile.open(args.corpus, "r:gz") as tar:
        member = next(m for m in tar.getmembers() if m.name.endswith("-sentences.txt"))
        f = tar.extractfile(member)
        assert f is not None
        for n, raw in enumerate(f):
            _, _, text = raw.decode("utf-8").rstrip("\n").partition("\t")
            words = [w.lower() for w in WORD.findall(text)]
            unigrams.update(words)
            counts.update(zip(words, words[1:]))
            if n % 200_000 == 0:
                print(f"{n} sentences, {len(counts)} pairs", flush=True)

    db = sqlite3.connect(args.out)
    db.execute("DROP TABLE IF EXISTS bigram")
    db.execute("DROP TABLE IF EXISTS unigram")
    db.execute("CREATE TABLE bigram (a TEXT, b TEXT, n INTEGER, PRIMARY KEY (a, b)) WITHOUT ROWID")
    db.execute("CREATE TABLE unigram (w TEXT PRIMARY KEY, n INTEGER) WITHOUT ROWID")
    db.executemany("INSERT INTO bigram VALUES (?, ?, ?)",
                   ((a, b, c) for (a, b), c in counts.items() if c >= args.min))
    db.executemany("INSERT INTO unigram VALUES (?, ?)", unigrams.items())
    db.commit()
    kept = db.execute("SELECT count(*) FROM bigram").fetchone()[0]
    print(f"done: {kept} pairs kept (≥{args.min}), {len(unigrams)} words")


if __name__ == "__main__":
    main()
