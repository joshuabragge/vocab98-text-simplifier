"""Score review.py against hand labels of one rewrite (spec §18).

    .venv/bin/python scripts/calibrate_review.py data/haiku/review3.json

GOLD: paragraphs of the Haiku Deutsche Bahn rewrite (round 3) with a real
problem, labelled by reading before tuning the reviewer. Prints precision
and recall of each check and of thresholds for the claim check, and of the
old swap-level check (English cosine < 0.8) for comparison.
"""

from __future__ import annotations

import json
import sys

from vocab98 import review

GOLD = {2, 3, 11, 12, 13, 14, 17, 18, 23, 24}   # 29 paragraphs; the rest are fine
OLD_CHECK = {3, 10, 12, 14, 18, 28}             # paragraphs with English cosine < 0.8 (§17)


def pr(flagged: set[int], n: int = 29) -> str:
    tp = len(flagged & GOLD)
    p = tp / len(flagged) if flagged else 0.0
    r = tp / len(GOLD)
    return f"flagged {len(flagged):2}  caught {tp:2}/{len(GOLD)}  false alarms {len(flagged - GOLD):2}  precision {p:.2f}  recall {r:.2f}"


def main() -> None:
    results = json.load(open(sys.argv[1], encoding="utf-8"))
    print(f"{'old check (cosine < 0.8)':40} {pr(OLD_CHECK)}")
    facts = {r["para"] for r in results if r["facts"]}
    grammar = {r["para"] for r in results if r["grammar"]}
    print(f"{'facts + roles only':40} {pr(facts)}")
    print(f"{'grammar only':40} {pr(grammar)}")
    for lost in (0.02, 0.05, 0.1, 0.2, 0.3):
        for changed in (0.8, 0.9, 0.95):
            claims = {r["para"] for r in results
                      if review.claim_issues(r.get("scores", []), set(r.get("new_numbers", [])), lost, changed)}
            label = f"all, lost<{lost} changed≥{changed}"
            print(f"{label:40} {pr(facts | grammar | claims)}    (claims alone: {pr(claims)[:40]})")


if __name__ == "__main__":
    main()
