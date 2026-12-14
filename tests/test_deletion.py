"""Which modifiers the statistics stage may delete (needs data/ and the spaCy model).

    .venv/bin/python -m unittest -v tests.test_deletion
"""

from __future__ import annotations

import unittest

from vocab98 import paths


@unittest.skipUnless((paths.DATA / "morph-de.json.gz").exists(), "lab data not built")
class DeletionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from vocab98 import resources
        cls.res = resources.load()

    def deletable(self, sentence, word):
        from vocab98 import pipeline
        t = next(t for t in self.res.nlp(sentence) if t.text == word)
        return bool(pipeline._deletable(t, self.res, True))

    def test_quantity_adjectives_stay(self):
        # gold set sw-00: "während seines fünfjährigen Dienstes" lost the five years
        self.assertFalse(self.deletable("Gregor war während seines fünfjährigen Dienstes nie krank.", "fünfjährigen"))
        self.assertFalse(self.deletable("Nach einer dreitägigen Pause ging es weiter.", "dreitägigen"))

    def test_plain_adjectives_still_go(self):
        self.assertTrue(self.deletable("Er trug einen roten Mantel.", "roten"))


if __name__ == "__main__":
    unittest.main()
