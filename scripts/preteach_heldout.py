"""Experiment (statistics plan WP8): choose the words to learn first by their
use in *other* texts. Prints percentage points only.

    .venv/bin/python scripts/preteach_heldout.py data/runs/<stamp>/report.json

own: the text's own top K (what a single-text list does). pool_count /
pool_texts: chosen from the other texts only (by total uncovered tokens, or
by how many of them use the word).
"""

from __future__ import annotations

import collections
import json
import pathlib
import sys


def gains(texts: dict[str, dict], k: int) -> dict[str, dict[str, float]]:
    """texts: name → {"counts": {word: uncovered tokens}, "tokens": n}."""
    out = {}
    for name, t in texts.items():
        others = [o["counts"] for n, o in texts.items() if n != name]
        total: collections.Counter = collections.Counter()
        used: collections.Counter = collections.Counter()
        for c in others:
            total.update(c)
            used.update(c.keys())
        chosen = {
            "own": sorted(t["counts"], key=lambda w: (-t["counts"][w], w))[:k],
            "pool_count": sorted(total, key=lambda w: (-total[w], w))[:k],
            "pool_texts": sorted(total, key=lambda w: (-used[w], -total[w], w))[:k],
        }
        out[name] = {c: 100 * sum(t["counts"].get(w, 0) for w in ws) / t["tokens"] for c, ws in chosen.items()}
    return out


def main() -> None:
    runs = json.loads(pathlib.Path(sys.argv[1]).read_text(encoding="utf-8"))["runs"]
    for reader in sorted({r["reader"] for r in runs}):
        texts = {r["text"]: {"counts": r["preteach"]["uncovered_counts"], "tokens": r["preteach"]["tokens"]}
                 for r in runs if r["reader"] == reader}
        for k in (5, 10, 25):
            table = gains(texts, k)
            print(f"\n{reader}, {k} words (points of core coverage)\n\n| Text | own | pool_count | pool_texts |\n|---|---|---|---|")
            for name, g in sorted(table.items()):
                print(f"| {name} | " + " | ".join(f"{v:.2f}" for v in g.values()) + " |")
            means = [sum(g[c] for g in table.values()) / len(table) for c in ("own", "pool_count", "pool_texts")]
            print("| mean | " + " | ".join(f"{v:.2f}" for v in means) + " |")


if __name__ == "__main__":
    main()
