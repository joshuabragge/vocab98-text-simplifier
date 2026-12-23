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



@unittest.skipUnless((paths.DATA / "morph-de.json.gz").exists(), "lab data not built")
class DeletionGuardTests(unittest.TestCase):
    """§34 delete_guards, on the wrong deletions of 2026-12-23 (§33)."""

    @classmethod
    def setUpClass(cls):
        from vocab98 import resources
        cls.res = resources.load()

    def deletable(self, sentence, word, guards):
        from vocab98 import pipeline
        t = next(t for t in self.res.nlp(sentence) if t.text == word)
        return bool(pipeline._deletable(t, self.res, True, guards))

    WRONG = [  # (sentence, word): deletable before the guards, wrong on reading
        ("Seine vielen, im Vergleich zu seinem sonstigen Umfang kläglich dünnen Beine flimmerten ihm hilflos "
         "vor den Augen.", "hilflos"),
        ("Es ist auch eine sonderbare Art, sich auf das Pult zu setzen und von der Höhe herab mit dem "
         "Angestellten zu reden.", "herab"),
        ("»Ach Gott,« dachte er, »was für einen anstrengenden Beruf habe ich gewählt!", "anstrengenden"),
        ("Für die Grenztruppen galt der Schießbefehl, der jahrzehntelang vor Gericht bestritten wurde.",
         "jahrzehntelang"),
        ("Seine vielen, im Vergleich zu seinem Umfang kläglich dünnen Beine flimmerten ihm vor den Augen.",
         "dünnen"),
    ]

    GOOD = [  # good deletions on reading: the guards must leave them alone
        ("Dies geschah unter dem wachsenden Druck der Bevölkerung.", "wachsenden"),
        ("Sie sollten langfristig das bestehende Energiesystem ablösen.", "bestehende"),
        ("Beuten bestanden dort aus geflochtenem Rohr oder aus gebranntem Ton.", "gebranntem"),
        ("Dieses Ziel wird für Deutschland durchaus als erreichbar angesehen.", "durchaus"),
        ("Es gibt etwa 25 Unterarten, die üblicherweise als Bienenrassen bezeichnet werden.", "üblicherweise"),
        ("Die Zucht wurde dadurch erschwert, dass die erwünschten Eigenschaften Leistungen des Volkes sind.",
         "erwünschten"),
        # review of §34: plain word order, numbers and a relative "was für"
        ("Er sagte, dass die Regierung neue Steuern plant.", "neue"),
        ("Heute stellt die Firma neue Geräte vor.", "neue"),
        ("Er schenkte Kindern kleine Geschenke.", "kleine"),
        ("Sie kauften zwei große Häuser.", "große"),
        ("Das ist, was für junge Leute wichtig ist.", "junge"),
    ]

    def test_guards_block_the_wrong_deletions(self):
        for sentence, word in self.WRONG:
            with self.subTest(word=word):
                self.assertFalse(self.deletable(sentence, word, True))

    def test_guards_keep_the_good_deletions(self):
        # the guards don't change the verdict (other rules may refuse some anyway)
        for sentence, word in self.GOOD:
            with self.subTest(word=word):
                self.assertEqual(self.deletable(sentence, word, True), self.deletable(sentence, word, False))

    def test_agreement_catches_a_bare_genitive(self):
        # Auswahl geeigneter Stämme → Auswahl Stämme: the delete-agreement path
        from vocab98.agreement import new_agreement_errors
        # the exact pair from the 2026-12-23 run (its logged agreement gate failed)
        tail = (" Stämme oder Rassen, die sich im Verbreitungsgebiet der Wildform mit dieser rückkreuzten "
                "und genetisch kaum von ihr unterscheidbar sind.")
        self.assertTrue(new_agreement_errors(
            self.res.nlp, "Die Bienenzucht vorher beruhte auf der Auswahl geeigneter" + tail,
            "Die Bienenzucht vorher beruhte auf der Auswahl" + tail))

    def test_directional(self):
        from vocab98 import pipeline
        for w in ("herab", "herunter", "hinauf", "hinein", "empor"):
            self.assertTrue(pipeline._directional(w), w)
        for w in ("hinten", "her", "hingegen", "durchaus", "hinsichtlich", "herzlich", "hinterher"):
            self.assertFalse(pipeline._directional(w), w)


if __name__ == "__main__":
    unittest.main()
