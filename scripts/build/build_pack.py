"""Build the German word-frequency pack, data/packs/freq-de.tsv.gz, from a
Leipzig Corpora Collection word list (CC BY).

    .venv/bin/python scripts/build/build_pack.py data/raw/leipzig/deu_news_2024_1M.tar.gz

Accepts the corpus tarball or its extracted `*-words.txt`. One line per
word, most frequent first, at most 100,000 lines: `<key>\t<q>`, where
Zipf (log10 of occurrences per billion words) = q × 0.04. The denominator
is every word token kept, before the list is cut. Keys are lowercased and
NFC-normalised, with invisible characters stripped and typographic
apostrophes folded onto U+0027; spellings that give the same key are summed.
A word is a letter followed by letters or combining marks, with an
apostrophe allowed between two letters; digits and punctuation are dropped.
Gzip is written with mtime 0, so the same corpus always gives the same bytes.

Same format as the packs in the Lichtung app, which bundles their first
20,000 lines.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import math
import pathlib
import tarfile
import unicodedata

QUANT_STEP = 0.04
TOP = 100_000
APOSTROPHES = ("’", "ʼ", "′")
# Format characters and U+2800, listed explicitly so the result doesn't
# depend on the interpreter's Unicode version.
STRIP_RANGES = (
    (0x00AD, 0x00AD), (0x0600, 0x0605), (0x061C, 0x061C), (0x06DD, 0x06DD),
    (0x070F, 0x070F), (0x0890, 0x0891), (0x08E2, 0x08E2), (0x180E, 0x180E),
    (0x200B, 0x200F), (0x202A, 0x202E), (0x2060, 0x2064), (0x2066, 0x206F),
    (0x2800, 0x2800), (0xFEFF, 0xFEFF), (0xFFF9, 0xFFFB), (0x110BD, 0x110BD),
    (0x110CD, 0x110CD), (0x13430, 0x1343F), (0x1BCA0, 0x1BCA3), (0x1D173, 0x1D17A),
    (0xE0001, 0xE0001), (0xE0020, 0xE007F),
)


def match_key(s: str) -> str:
    s = "".join(c for c in s if not any(lo <= ord(c) <= hi for lo, hi in STRIP_RANGES))
    s = "".join("'" if c in APOSTROPHES else c for c in s)
    return unicodedata.normalize("NFC", s.lower())


def is_word(s: str) -> bool:
    if not s or not unicodedata.category(s[0]).startswith("L"):
        return False
    i = 1
    while i < len(s):
        cat = unicodedata.category(s[i])
        if cat[0] in "LM":
            i += 1
        elif s[i] in ("'",) + APOSTROPHES and i + 1 < len(s) and unicodedata.category(s[i + 1]).startswith("L"):
            i += 2
        else:
            return False
    return True


def read_words(path: pathlib.Path) -> list[str]:
    """Lines of the `*-words.txt` list, from a tarball (read in memory,
    nothing extracted) or a plain file."""
    if path.suffix == ".txt":
        return path.read_text(encoding="utf-8", errors="replace").split("\n")
    with tarfile.open(path, "r:*") as tf:
        for m in tf:
            if m.isfile() and m.name.endswith("-words.txt"):
                return tf.extractfile(m).read().decode("utf-8", errors="replace").split("\n")
    raise SystemExit(f"{path.name}: no *-words.txt inside")


def build(lines: list[str], top: int = TOP) -> str:
    counts: dict[str, int] = {}
    for line in lines:
        parts = line.rstrip("\r").split("\t")
        if len(parts) < 3:
            continue
        try:
            n = int(parts[2])
        except ValueError:
            continue
        key = match_key(parts[1])
        if n > 0 and is_word(key):
            counts[key] = counts.get(key, 0) + n
    total = sum(counts.values())
    ranked = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:top]
    return "".join(f"{k}\t{max(0, min(255, round(math.log10(n / total * 1e9) / QUANT_STEP)))}\n" for k, n in ranked)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("corpus", type=pathlib.Path, help="Leipzig deu_news_2024_1M.tar.gz or its -words.txt")
    ap.add_argument("--out", type=pathlib.Path, default=pathlib.Path("data/packs/freq-de.tsv.gz"))
    args = ap.parse_args()
    text = build(read_words(args.corpus))
    buf = io.BytesIO()
    with gzip.GzipFile(filename="", mode="wb", fileobj=buf, mtime=0) as gz:
        gz.write(text.encode("utf-8"))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes(buf.getvalue())
    print(f"{args.out}: {text.count(chr(10))} words, sha256 {hashlib.sha256(buf.getvalue()).hexdigest()}")


if __name__ == "__main__":
    main()
