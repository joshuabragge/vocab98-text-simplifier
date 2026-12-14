"""Learn German inflection and lemma frequency from a news corpus.

Runs spaCy over a sample of Leipzig sentences and counts, for every
(lemma, STTS tag, morphology) the surface forms seen. The pipeline uses this to
put a synonym into the same form as the word it replaces, and to give each
lemma a frequency (Zipf) for the simulated readers.

    .venv/bin/python scripts/build/build_morph.py --corpus <deu_news_2024_1M.tar.gz> \
        --sentences 300000 --out data/morph-de.json.gz
"""

from __future__ import annotations

import argparse
import collections
import gzip
import json
import math
import tarfile

import spacy

POS_KEPT = {"NOUN", "VERB", "AUX", "ADJ", "ADV"}


def read_sentences(path: str, limit: int):
    with tarfile.open(path, "r:gz") as tar:
        member = next(m for m in tar.getmembers() if m.name.endswith("-sentences.txt"))
        f = tar.extractfile(member)
        assert f is not None
        for i, raw in enumerate(f):
            if i >= limit:
                break
            line = raw.decode("utf-8").rstrip("\n")
            _, _, text = line.partition("\t")
            if text:
                yield text


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--sentences", type=int, default=300_000)
    ap.add_argument("--processes", type=int, default=4)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    nlp = spacy.load("de_core_news_lg", disable=["parser", "ner"])
    forms: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    genders: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    lemma_counts: collections.Counter = collections.Counter()
    total = 0

    texts = read_sentences(args.corpus, args.sentences)
    for n, doc in enumerate(nlp.pipe(texts, batch_size=500, n_process=args.processes)):
        for t in doc:
            if not t.is_alpha:
                continue
            total += 1
            lemma_counts[t.lemma_] += 1
            if t.pos_ not in POS_KEPT:
                continue
            # STTS tag, not just POS: it separates VVIZU (anzukündigen) from
            # VVINF, ADJA (attributive) from ADJD, VVPP from VVFIN
            key = f"{t.lemma_}|{t.tag_}|{t.morph}"
            forms[key][t.text] += 1
            if t.pos_ == "NOUN":
                g = t.morph.get("Gender")
                if g:
                    genders[t.lemma_][g[0]] += 1
        if n % 50_000 == 0:
            print(f"{n} sentences", flush=True)

    out = {
        "tokens": total,
        "sentences": args.sentences,
        # most common surface form per (lemma|tag|morph), plus how often seen
        "forms": {k: [c.most_common(1)[0][0], sum(c.values())] for k, c in forms.items()},
        "gender": {k: c.most_common(1)[0][0] for k, c in genders.items()},
        # lemma Zipf = log10(per-billion frequency)
        "lemma_zipf": {
            k: round(math.log10(v / total * 1e9), 3) for k, v in lemma_counts.items() if v >= 2
        },
    }
    with gzip.open(args.out, "wt", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False)
    print(f"done: {total} tokens, {len(out['forms'])} form keys, {len(out['lemma_zipf'])} lemmas")


if __name__ == "__main__":
    main()
