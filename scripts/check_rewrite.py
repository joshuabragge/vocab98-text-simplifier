"""Compare a rewrite with the original, paragraph by paragraph.

    .venv/bin/python scripts/check_rewrite.py original.txt rewrite.txt

Both files: one paragraph per line, same number of lines. For each
paragraph: English chrF and cosine (opus-mt-de-en + MiniLM), new
LanguageTool errors, and word counts. Needs LanguageTool on :8081.
"""

from __future__ import annotations

import pathlib
import sys

from vocab98 import checks


def main() -> None:
    a = [ln for ln in pathlib.Path(sys.argv[1]).read_text(encoding="utf-8").splitlines() if ln.strip()]
    b = [ln for ln in pathlib.Path(sys.argv[2]).read_text(encoding="utf-8").splitlines() if ln.strip()]
    if len(a) != len(b):
        print(f"paragraph count differs: {len(a)} vs {len(b)}")
    c = checks.Checker()
    for i, (x, y) in enumerate(zip(a, b), 1):
        (chrf, cos), = c.meaning([x], [y])
        errs = checks.new_grammar_errors(x, y)
        print(f"para {i:2}: chrF {chrf:5.1f}  cos {cos:.3f}  words {len(x.split()):3} → {len(y.split()):3}  "
              f"new grammar errors: {' '.join(errs) or '—'}")


if __name__ == "__main__":
    main()
