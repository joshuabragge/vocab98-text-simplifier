"""Count 1–3-grams over Leipzig German corpora for ngram.NgramModel.

Words → integer ids (first seen, first numbered; capped at 2^21, the rest
share <unk>). Each sentence becomes  <s> <s> w1 … wn </s>, all sentences are
concatenated, and every window of 1, 2 and 3 ids is packed into one uint64.
Counting is then numpy: unique + merge per chunk. Windows across sentence
boundaries only produce </s>/<s> grams, harmless for scoring.

Sentences that occur in the lab's own test texts are skipped, so the model
can't simply prefer the original wording of a text it has seen.

    .venv/bin/python scripts/build/build_ngrams.py --out data/ngram-de \\
        <corpus1.tar.gz> <corpus2.tar.gz> …
"""

from __future__ import annotations

import argparse
import json
import pathlib
import tarfile
import time

import numpy as np

from vocab98.ngram import BITS, BOS, EOS, UNK, V, words

CHUNK = 500_000  # sentences per numpy pass


def sentences(path: pathlib.Path):
    with tarfile.open(path, "r:gz") as tar:
        member = next(m for m in tar.getmembers() if m.name.endswith("-sentences.txt"))
        f = tar.extractfile(member)
        assert f is not None
        for raw in f:
            _, _, text = raw.decode("utf-8", "replace").rstrip("\n").partition("\t")
            if text:
                yield text


def merge(acc: tuple[np.ndarray, np.ndarray] | None, keys: np.ndarray, counts: np.ndarray):
    if acc is None:
        return keys, counts
    k = np.concatenate([acc[0], keys])
    c = np.concatenate([acc[1], counts])
    uk, inv = np.unique(k, return_inverse=True)
    return uk, np.bincount(inv, weights=c).astype(np.uint64)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("corpora", nargs="+", type=pathlib.Path)
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--texts", type=pathlib.Path, default=pathlib.Path("data/texts"))
    ap.add_argument("--min", type=int, default=2, help="prune 2- and 3-grams seen fewer times")
    args = ap.parse_args()

    exclude = set()
    for tp in args.texts.glob("*.txt"):
        import re
        for sent in re.split(r"(?<=[.!?])\s+", tp.read_text(encoding="utf-8")):
            ws = words(sent)
            if len(ws) >= 4:
                exclude.add(" ".join(ws))

    vocab: dict[str, int] = {"<s>": BOS, "</s>": EOS}
    acc: dict[int, tuple[np.ndarray, np.ndarray] | None] = {1: None, 2: None, 3: None}
    total = skipped = n = 0
    buf: list[int] = []
    t0 = time.time()

    def flush():
        nonlocal buf
        if not buf:
            return
        a = np.array(buf, dtype=np.uint64)
        grams = {1: a, 2: (a[:-1] << BITS) | a[1:], 3: (a[:-2] << (2 * BITS)) | (a[1:-1] << BITS) | a[2:]}
        for k, g in grams.items():
            uk, uc = np.unique(g, return_counts=True)
            acc[k] = merge(acc[k], uk, uc.astype(np.uint64))
        buf = []

    for corpus in args.corpora:
        for text in sentences(corpus):
            ws = words(text)
            if not ws:
                continue
            if " ".join(ws) in exclude:
                skipped += 1
                continue
            ids = []
            for w in ws:
                i = vocab.get(w)
                if i is None:
                    i = len(vocab) if len(vocab) < UNK else UNK
                    if i != UNK:
                        vocab[w] = i
                ids.append(i)
            buf += [BOS, BOS] + ids + [EOS]
            total += len(ws)
            n += 1
            if n % CHUNK == 0:
                flush()
                print(f"{n} sentences, {total} tokens, vocab {len(vocab)}, "
                      f"{len(acc[3][0])} trigrams, {time.time() - t0:.0f}s", flush=True)
        print(f"done {corpus.name}", flush=True)
    flush()

    args.out.mkdir(parents=True, exist_ok=True)
    for k in (1, 2, 3):
        keys, counts = acc[k]
        if k > 1:
            keep = counts >= args.min
            keys, counts = keys[keep], counts[keep]
        np.save(args.out / f"keys{k}.npy", keys.astype(np.uint64))
        np.save(args.out / f"counts{k}.npy", np.minimum(counts, 2**32 - 1).astype(np.uint32))
    (args.out / "vocab.json").write_text(json.dumps(vocab, ensure_ascii=False), encoding="utf-8")
    (args.out / "meta.json").write_text(json.dumps({
        "tokens": total, "sentences": n, "skipped_test_sentences": skipped, "vocab": len(vocab),
        "vocab_cap": V, "min_count": args.min, "corpora": [c.name for c in args.corpora],
        "grams": {k: int(len(np.load(args.out / f"keys{k}.npy", mmap_mode="r"))) for k in (1, 2, 3)},
    }, indent=2))
    print(f"saved: {n} sentences, {total} tokens, skipped {skipped} test sentences, {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
