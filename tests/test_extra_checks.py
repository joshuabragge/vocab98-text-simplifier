"""Unit tests for extra_checks: form checks and sense checks, no models/data."""

import unittest

from vocab98.extra_checks import form_issues, sense_issues


class FakeToken:
    def __init__(self, text, pos_, tag_, lemma_):
        self.text = text
        self.pos_ = pos_
        self.tag_ = tag_
        self.lemma_ = lemma_
        self.is_space = False


class FakeDoc(list):
    pass


class FakeNlp:
    """Splits on spaces; tokens given as (text, pos, tag, lemma) tuples."""

    def __call__(self, text):
        if isinstance(text, tuple):
            return FakeDoc(FakeToken(*t) for t in text)
        return FakeDoc(FakeToken(*t) for t in text.split())


class FakeRes:
    def __init__(self, glosses):
        self._g = glosses

    def short_glosses(self, lemma):
        return self._g.get(lemma, [])


class FormIssuesTest(unittest.TestCase):
    def setUp(self):
        self.nlp = FakeNlp()

    def test_ok(self):
        before = (("der", "DET", "ART", "der"), ("Mann", "NOUN", "NN", "Mann"), ("kommt", "VERB", "VVFIN", "kommen"))
        after = (("der", "DET", "ART", "der"), ("Mann", "NOUN", "NN", "Mann"), ("ging", "VERB", "VVFIN", "gehen"))
        self.assertEqual(form_issues(self.nlp, before, after), [])

    def test_ellipsis(self):
        before = (("er", "Pron", "PPER", "er"),)
        after = (("er", "Pron", "PPER", "er"), ("...", "X", "XY", "..."))
        self.assertIn("ellipsis", form_issues(self.nlp, before, after))

    def test_sich_doubled(self):
        before = (("sich", "Pron", "PRF", "sich"),)
        after = (("sich", "Pron", "PRF", "sich"), ("sich", "Pron", "PRF", "sich"))
        self.assertIn("sich doubled", form_issues(self.nlp, before, after))

    def test_zu_lost(self):
        before = (("zu", "PART", "PTKZU", "zu"), ("laufen", "VERB", "VVINF", "laufen"))
        after = (("laufen", "VERB", "VVINF", "laufen"),)
        self.assertIn("zu lost", form_issues(self.nlp, before, after))

    def test_finite_verb_lost(self):
        before = (("kommt", "VERB", "VVFIN", "kommen"), ("laufen", "VERB", "VVINF", "laufen"))
        after = (("laufen", "VERB", "VVINF", "laufen"),)
        self.assertIn("finite verb lost", form_issues(self.nlp, before, after))

    def test_verb_repeated(self):
        before = (("er", "Pron", "PPER", "er"), ("sagt", "VERB", "VVFIN", "sagen"), ("schläft", "VERB", "VVFIN", "schlafen"))
        after = (("er", "Pron", "PPER", "er"), ("sagt", "VERB", "VVFIN", "sagen"), ("sagen", "VERB", "VVFIN", "sagen"))
        self.assertIn("verb repeated", form_issues(self.nlp, before, after))

    def test_verb_repeated_not_when_pair_existed_before(self):
        before = (("sagt", "VERB", "VVFIN", "sagen"), ("sagen", "VERB", "VVFIN", "sagen"))
        after = (("sagt", "VERB", "VVFIN", "sagen"), ("sagen", "VERB", "VVFIN", "sagen"))
        self.assertNotIn("verb repeated", form_issues(self.nlp, before, after))


class SenseIssuesTest(unittest.TestCase):
    def setUp(self):
        self.nlp = FakeNlp()
        self.res = FakeRes({"Mann": ["man"], "Herr": ["man, gentleman"], "Hund": ["dog"]})

    def issues(self, new):
        before = (("der", "DET", "ART", "der"), ("Mann", "NOUN", "NN", "Mann"))
        after = (("der", "DET", "ART", "der"), (new, "NOUN", "NN", new))
        return sense_issues(self.res, self.nlp, "the man", before, after)

    def test_shared_sense_ok(self):
        self.assertEqual(self.issues("Herr"), [])

    def test_unshared_sense_flagged(self):
        self.assertEqual(self.issues("Hund"), ["no shared sense: Mann -> Hund"])


if __name__ == "__main__":
    unittest.main()
