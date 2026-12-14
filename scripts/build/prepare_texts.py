"""Turn the raw downloads in data/raw/texts/ into lab texts in data/texts/.

One paragraph per line, trimmed to roughly --words words. Wikipedia
extracts lose their section headings; Gutenberg loses its licence header;
Wikisource loses its template and markup.

    .venv/bin/python scripts/build/prepare_texts.py --words 800
"""

from __future__ import annotations

import argparse
import html
import json
import pathlib
import re

RAW = pathlib.Path("data/raw/texts")
OUT = pathlib.Path("data/texts")


def trim(paragraphs: list[str], words: int) -> list[str]:
    kept, n = [], 0
    for p in paragraphs:
        p = re.sub(r"\s+", " ", p).strip()
        if len(p.split()) < 8:  # headings, captions, list fragments
            continue
        kept.append(p)
        n += len(p.split())
        if n >= words:
            break
    return kept


def wikipedia(path: pathlib.Path) -> list[str]:
    data = json.loads(path.read_text())
    page = next(iter(data["query"]["pages"].values()))
    lines = page["extract"].split("\n")
    return [ln for ln in lines if ln.strip() and not ln.startswith("=")]


def gutenberg_kafka(path: pathlib.Path) -> list[str]:
    text = path.read_text(encoding="utf-8")
    start = text.index("Als Gregor Samsa")
    end = text.find("*** END OF")
    body = text[start:end]
    return [p.replace("\n", " ") for p in re.split(r"\n\s*\n", body)]


def wikisource(path: pathlib.Path) -> list[str]:
    """Rendered Wikisource HTML (action=render): keep the <p> paragraphs."""
    text = path.read_text(encoding="utf-8")
    paras = re.findall(r"<p>(.*?)</p>", text, flags=re.S)
    return [html.unescape(re.sub(r"<[^>]+>", "", p)) for p in paras]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--words", type=int, default=800)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    jobs = {f"wiki-{p.stem[5:].lower()}": (wikipedia, p) for p in RAW.glob("wiki-*.json")}
    if (RAW / "kafka.txt").exists():
        jobs["fiction-kafka"] = (gutenberg_kafka, RAW / "kafka.txt")
    if (RAW / "rumpel.html").exists():
        jobs["fiction-rumpelstilzchen"] = (wikisource, RAW / "rumpel.html")

    for name, (fn, path) in sorted(jobs.items()):
        paras = trim(fn(path), args.words)
        (OUT / f"{name}.txt").write_text("\n".join(paras) + "\n", encoding="utf-8")
        print(f"{name}: {len(paras)} paragraphs, {sum(len(p.split()) for p in paras)} words")


if __name__ == "__main__":
    main()
