"""Agreement check on real spaCy parses (needs de_core_news_lg, ~5 s).

    .venv/bin/python -m unittest -v tests.test_agreement
"""

from __future__ import annotations

import unittest

from vocab98 import agreement

try:
    import spacy
    NLP = spacy.load("de_core_news_lg")
except Exception:  # model not installed
    NLP = None


@unittest.skipIf(NLP is None, "de_core_news_lg not installed")
class AgreementTests(unittest.TestCase):
    def new(self, before, after):
        return agreement.new_agreement_errors(NLP, before, after)

    def test_catches_errors_that_slipped_through(self):
        self.assertTrue(self.new("Die Passagiere trugen bei.", "Die Passagiere half."))
        self.assertTrue(self.new("Die DB ist eine Aktiengesellschaft.", "Die DB ist ein Aktiengesellschaft."))
        self.assertTrue(self.new("Der Vorstand besteht aus acht Mitgliedern.", "Der Vorstand bestehen aus acht Mitgliedern."))
        self.assertTrue(self.new("dem tschechischen ČD-Netz", "dem tschechisch ČD-Netz"))

    def test_passes_good_edits(self):
        self.assertEqual(self.new("Die Logistikunternehmen transportierten Güter.",
                                  "Die Transportunternehmen transportierten Güter."), [])
        self.assertEqual(self.new("Die Mauer verlief meist hinter der Grenze.", "Die Mauer lief meist hinter der Grenze."), [])
        self.assertEqual(self.new("nach dem Schweizer SBB-Netz", "nach dem Schweizer Bahnnetz"), [])
        self.assertEqual(self.new("ein lila Kleid", "ein rosa Kleid"), [])


if __name__ == "__main__":
    unittest.main()
