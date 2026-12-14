"""This repository is public: no personal data, local paths or vocabulary
exports in tracked files. Runs in under a second, needs only git.

    .venv/bin/python -m unittest -v tests.test_hygiene
"""

from __future__ import annotations

import pathlib
import re
import subprocess
import unittest

ROOT = pathlib.Path(__file__).resolve().parent.parent
# Addresses allowed in tracked files: placeholders and data publishers'
# contact addresses that appear in downloaded licence headers we quote.
EMAIL_OK = {"noreply@anthropic.com"}
EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
HOME_PATH = re.compile(r"/(Users|home)/[a-z][a-z0-9_-]+/")


def tracked() -> list[pathlib.Path]:
    out = subprocess.run(["git", "ls-files", "-z"], cwd=ROOT, capture_output=True, check=True).stdout
    return [ROOT / f for f in out.decode().split("\0") if f]


class HygieneTests(unittest.TestCase):
    def test_no_vocabulary_or_data_tracked(self):
        bad = [p for p in tracked() if "/data/" in f"/{p.relative_to(ROOT)}" or p.name == "de.json"]
        self.assertEqual(bad, [], "vocabulary exports and data/ stay local")

    def test_no_home_paths_or_emails(self):
        problems = []
        for p in tracked():
            try:
                text = p.read_text(encoding="utf-8")
            except (UnicodeDecodeError, IsADirectoryError):
                continue
            if HOME_PATH.search(text):
                problems.append(f"{p.relative_to(ROOT)}: local path")
            for m in EMAIL.findall(text):
                if m not in EMAIL_OK and not m.endswith("@example.com"):
                    problems.append(f"{p.relative_to(ROOT)}: {m}")
        self.assertEqual(problems, [])


if __name__ == "__main__":
    unittest.main()
