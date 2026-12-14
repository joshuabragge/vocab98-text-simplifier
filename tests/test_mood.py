"""Mood check on real parses (needs de_core_news_lg).

    .venv/bin/python -m unittest -v tests.test_mood
"""

from __future__ import annotations

import unittest

from vocab98 import review

try:
    import spacy
    NLP = spacy.load("de_core_news_lg")
except Exception:  # model not installed
    NLP = None


@unittest.skipIf(NLP is None, "de_core_news_lg not installed")
class MoodTests(unittest.TestCase):
    def test_statement_turned_hypothetical(self):
        # §25: Waren … gehandelt worden (had been) → Wären (counterfactual)
        self.assertTrue(review.mood_issues(
            NLP, "Waren erneuerbare Energien zuvor als Ergänzung gehandelt worden, wurden sie als Alternative gesehen.",
            "Wären erneuerbare Energien zuvor als Ergänzung gehandelt worden, so wurden sie als Alternative gesehen."))

    def test_same_mood_passes(self):
        self.assertEqual(review.mood_issues(
            NLP, "Es wäre eine Steigerung um 15 GW notwendig.",
            "Dies würde eine Steigerung um 15 GW erfordern."), [])
        self.assertEqual(review.mood_issues(NLP, "Im Jahr 2025 belief sich die Zahl auf 1,93 Milliarden.",
                                            "Im Jahr 2025 betrug die Zahl 1,93 Milliarden."), [])


if __name__ == "__main__":
    unittest.main()
