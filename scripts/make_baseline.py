"""Freeze a lab run's numbers as a regression baseline (numbers only, no text).

    .venv/bin/python scripts/make_baseline.py data/runs/<stamp>/report.json --out tests/regression/baseline-sim-B1.json

test_regression.py compares new code against these. The simulated-reader
baseline is committed; one made from the maintainer's vocabulary goes to data/
(git-ignored), since it is derived from a private list.
"""

from __future__ import annotations

import argparse
import json
import pathlib

FIELDS = ("coverage_before", "coverage_full_before", "coverage_after", "coverage_full_after",
          "glosses_needed_after", "tokens_counted")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("reports", nargs="+", type=pathlib.Path)
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--note", default="")
    args = ap.parse_args()
    runs: dict[str, dict[str, dict]] = {}
    for rp in args.reports:
        for r in json.loads(rp.read_text())["runs"]:
            row = {f: r[f] for f in FIELDS}
            row["edits"] = sum(r["edits"].values())
            runs.setdefault(r["reader"], {})[r["text"]] = row
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"note": args.note, "source": [p.parent.name for p in args.reports],
                                    "runs": runs}, indent=2, ensure_ascii=False) + "\n")
    print(f"wrote {args.out}: " + ", ".join(f"{k} ({len(v)} texts)" for k, v in runs.items()))


if __name__ == "__main__":
    main()
