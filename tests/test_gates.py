"""The deterministic gates on real cases from the design notebook (needs
data/ and the spaCy model, ~15 s).

    .venv/bin/python -m unittest -v tests.test_gates
"""

from __future__ import annotations

import unittest

from vocab98 import paths


@unittest.skipUnless((paths.DATA / "morph-de.json.gz").exists(), "lab data not built")
class ReinflectedCompoundTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from vocab98 import resources
        cls.res = resources.load()

    def sanity(self, a, b):
        from vocab98 import checks
        return [i for i in checks.german_sanity(self.res, a, b) if i.startswith("re-inflected")]

    def test_catches_an_ending_that_makes_another_noun(self):
        # §23: Gesamtbetriebsrates (Rat) → Gesamtbetriebsrate (Rate, the fee)
        self.assertTrue(self.sanity("Manfred Scholze (Vorsitzender des Gesamtbetriebsrates DB Fernverkehr AG)",
                                    "Manfred Scholze (Vorsitzender der DB Fernverkehr AG Gesamtbetriebsrate)"))

    def test_passes_real_inflections_and_swaps(self):
        for a, b in [("Der Ausbau des Eisenbahnnetzes.", "Den Eisenbahnnetz ausbauen."),
                     ("Die Länge des Schienennetzes beträgt 33.000 Kilometer.", "Das Schienennetz ist lang."),
                     ("Der Betriebsrat wählt.", "Die Betriebsräte wählen."),
                     ("Die Fernverkehrszüge fahren.", "Der Fernverkehrszug fährt."),
                     ("Der Personennahverkehr wächst.", "Der Personenfernverkehr wächst."),   # anchoring's job
                     ("Die Bundesregierung entschied.", "Die Bundesrepublik entschied.")]:
            with self.subTest(b=b):
                self.assertEqual(self.sanity(a, b), [])


if __name__ == "__main__":
    unittest.main()
