"""Lexical anchoring on real cases (needs data/ and the spaCy model, ~20 s).

    .venv/bin/python -m unittest -v tests.test_anchor
"""

from __future__ import annotations

import pathlib
import unittest

from vocab98 import paths

HERE = pathlib.Path(__file__).parent


@unittest.skipUnless((paths.DATA / "morph-de.json.gz").exists(), "lab data not built")
class AnchorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from vocab98 import resources
        cls.res = resources.load()

    def un(self, a, b):
        from vocab98 import anchor
        return anchor.unanchored(self.res, a, b)

    def test_rejects_wrong_sense(self):
        self.assertIn("Hauptstadt", self.un(
            "Die Bahn ist eine Aktiengesellschaft, deren Kapital vom Bund gehalten wird.",
            "Die Bahn ist eine Aktiengesellschaft, deren Hauptstadt der Bund besitzt."))

    def test_keeps_related_words(self):
        self.assertEqual(self.un("Davon beförderte die DB 136 Millionen Reisende auf ihren Fernlinien.",
                                 "Davon transportierte die DB 136 Millionen Passagiere auf ihren Langstreckenlinien."), [])
        self.assertEqual(self.un("Mehr als 5400 Kilometer des Streckennetzes wurden stillgelegt.",
                                 "Mehr als 5400 Kilometer des Netzes wurden geschlossen."), [])
        self.assertEqual(self.un("Der Anteil sollte 2024 ansteigen.", "Der Anteil dürfte im Jahr 2024 steigen."), [])


    def test_counts_occurrences_not_presence(self):
        # §23: int8 paraphrase turned Nahverkehr into a second Fernverkehr
        orig = ("Unter dem Dach des DB-Konzerns betreiben DB Fernverkehr (Personenfernverkehr), "
                "DB Regio (Personennahverkehr) und DB Cargo (Schienengüterverkehr) das operative Geschäft.")
        cand = ("Unter dem Dach des DB-Konzerns betreiben DB Fernverkehr (Personenfernverkehr), "
                "DB Regio (Personenfernverkehr) und DB Cargo (Schienengüterverkehr) das operative Geschäft.")
        self.assertIn("Personenfernverkehr", self.un(orig, cand))

    def test_plain_repetition_is_fine(self):
        self.assertEqual(self.un("Die Bahn betreibt das Schienennetz und baut es aus.",
                                 "Die Bahn betreibt das Schienennetz und baut das Schienennetz aus."), [])


    def test_compound_lemmas_and_synonym_heads(self):
        # gold set ap-14, ap-20: truncated lemmas (Verkehrsabkomme) made good swaps fail;
        # same modifier with a synonymous head is related, an unrelated one isn't
        self.assertEqual(self.un("Das Unternehmen erwirtschaftet Teile seines Umsatzes über Verkehrsverträge.",
                                 "Das Unternehmen verdient Teile seines Umsatzes über Verkehrsabkommen."), [])
        self.assertEqual(self.un("Ein großer Teil der Fahrten wird von Eisenbahnverkehrsunternehmen durchgeführt.",
                                 "Ein großer Teil der Fahrten wird von Zugunternehmen durchgeführt."), [])
        self.assertIn("Personenbusfahren", self.un("DB Regio (Personennahverkehr) fährt.",
                                                   "DB Regio (Personenbusfahren) fährt."))


if __name__ == "__main__":
    unittest.main()
