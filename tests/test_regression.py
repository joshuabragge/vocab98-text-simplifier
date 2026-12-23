"""Regression checks against frozen baselines (regression/*.json, data/regression-*.json).

Fast (always, ~30 s, needs data/ and the spaCy model): with the legacy
cognate rule (pipeline.LEGACY_COGNATES) the counting is unchanged, so every
text's starting core and full coverage must match the baseline exactly. The
§25 cognate rule may move core coverage, within bounds, and only through
which words count as cognates.

Slow (VOCAB98_SLOW=1, needs LanguageTool on :8081; tens of minutes): the
full pipeline. Legacy settings (pipeline.LEGACY) must reproduce the baseline; the defaults must stay within a point of it and
leave better words unknown.

    .venv/bin/python -m unittest -v tests.test_regression
    VOCAB98_SLOW=1 .venv/bin/python -m unittest -v tests.test_regression
"""

from __future__ import annotations

import json
import os
import pathlib
import unittest

from vocab98 import paths

HERE = pathlib.Path(__file__).parent
DATA = paths.DATA
SLOW = os.environ.get("VOCAB98_SLOW") == "1"
BASELINES = [HERE / "regression" / "baseline-sim-B1.json", DATA / "regression-baseline-real.json"]


def _available() -> bool:
    return (DATA / "morph-de.json.gz").exists() and (DATA / "texts").exists()


@unittest.skipUnless(_available(), "lab data not built (see README)")
class Regression(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from vocab98 import pipeline, readers, resources
        cls.pipeline = pipeline
        cls.res = resources.load()
        cls.baselines = {}
        for path in BASELINES:
            if path.exists():
                cls.baselines.update(json.loads(path.read_text())["runs"])
        cls.readers = {}
        for name in cls.baselines:
            if name.startswith("sim-"):
                cls.readers[name] = readers.simulate(cls.res.lemma_zipf, name[4:], 0)
            elif name.startswith("export-L") and (DATA / "de.json").exists():
                cls.readers[name] = readers.export_reader(cls.res, DATA / "de.json", int(name[8]))
        cls.texts = {p.stem: [ln for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
                     for p in sorted((DATA / "texts").glob("*.txt"))}

    def cases(self):
        for reader, texts in self.baselines.items():
            if reader not in self.readers:
                continue
            for text, base in texts.items():
                if text in self.texts:
                    yield reader, text, base

    def test_counting_unchanged(self):
        p = self.pipeline.Params(**self.pipeline.LEGACY_COGNATES)
        n = 0
        for reader, text, base in self.cases():
            toks = self.pipeline.analyse(self.res, self.texts[text], p)
            d = self.pipeline.Doc(self.res, toks, self.readers[reader], p)
            with self.subTest(reader=reader, text=text):
                self.assertAlmostEqual(d.coverage(), base["coverage_before"], places=4)
                self.assertAlmostEqual(d.coverage_full(), base["coverage_full_before"], places=4)
                self.assertEqual(len(d.counted()), base["tokens_counted"])
            n += 1
        self.assertGreater(n, 0, "no baseline matched the available readers/texts")

    def test_cognate_rule_changes_only_cognates(self):
        """Default vs legacy cognates: same tokens counted, full coverage
        identical, core coverage within 2 points, and every token whose
        status changed is one whose cognate flag changed."""
        new_p = self.pipeline.Params()
        old_p = self.pipeline.Params(**self.pipeline.LEGACY_COGNATES)
        for reader, text, _ in self.cases():
            new = self.pipeline.Doc(self.res, self.pipeline.analyse(self.res, self.texts[text], new_p),
                                    self.readers[reader], new_p)
            old = self.pipeline.Doc(self.res, self.pipeline.analyse(self.res, self.texts[text], old_p),
                                    self.readers[reader], old_p)
            with self.subTest(reader=reader, text=text):
                self.assertEqual(len(new.counted()), len(old.counted()))
                self.assertAlmostEqual(new.coverage_full(), old.coverage_full(), places=6)
                self.assertLess(abs(new.coverage() - old.coverage()), 0.02)
                for a, b in zip(new.toks, old.toks):
                    if a.counted and new.known(a) != old.known(b):
                        self.assertNotEqual(a.cognate, b.cognate, a.text)

    _runs: dict = {}

    def _run(self, **kw):
        """Full pipeline over every case; memoised per settings, so the
        legacy run is shared between the two slow tests."""
        from vocab98 import checks
        key = tuple(sorted(kw.items()))
        if key in self._runs:
            return self._runs[key]
        if not hasattr(type(self), "_checker"):
            type(self)._checker = checks.Checker()
        out = self._runs[key] = {}
        for reader, text, base in self.cases():
            r = self.pipeline.run(self.res, self._checker, self.texts[text], self.readers[reader],
                                  self.pipeline.Params(**kw))
            out[(reader, text)] = (r.metrics, base)
        return out

    @unittest.skipUnless(SLOW, "set VOCAB98_SLOW=1")
    def test_legacy_settings_reproduce_baseline(self):
        for (reader, text), (m, base) in self._run(**self.pipeline.LEGACY).items():
            with self.subTest(reader=reader, text=text):
                self.assertAlmostEqual(m["coverage_after"], base["coverage_after"], delta=0.003)
                self.assertLessEqual(abs(sum(m["edits"].values()) - base["edits"]), 2)

    @unittest.skipUnless(SLOW, "set VOCAB98_SLOW=1")
    def test_defaults_stay_close_and_leave_better_words(self):
        """New defaults vs legacy settings, same code and metric definitions
        (legacy itself is pinned to the frozen baseline above). Coverage may
        drop only by the words kept on purpose (the learning budget) plus
        half a point; glosses to the target within 15%; the words left
        unknown must be worth more to learn on average.

        The deletion guards (§34) refuse wrong deletions on purpose, and each
        refused word then needs a gloss, so the 15% envelope is checked
        without them, and their own effect apart: glosses may rise by at most
        the deletions they refused, plus the same 3 of slack."""
        new = self._run()
        unguarded = self._run(delete_guards=False)
        old = self._run(**self.pipeline.LEGACY)
        gains, rows = [], []
        for key, (m, _) in new.items():
            o = old[key][0]
            kept_share = m["protected_tokens"] / max(m["tokens_after"], 1)
            with self.subTest(reader=key[0], text=key[1]):
                self.assertGreaterEqual(m["coverage_after"], o["coverage_after"] - kept_share - 0.005)
                self.assertAlmostEqual(m["coverage_full_after"], o["coverage_full_after"],
                                       delta=kept_share + 0.005)
                u = unguarded[key][0]
                self.assertLessEqual(abs(u["glosses_needed_after"] - o["glosses_needed_after"]),
                                     max(3, 0.15 * o["glosses_needed_after"]))
                refused = max(0, u["edits"].get("delete", 0) - m["edits"].get("delete", 0))
                self.assertLessEqual(m["glosses_needed_after"] - u["glosses_needed_after"], refused + 3)
            a, b = m["value_left_unknown"], o["value_left_unknown"]
            rows.append(f"{key[0]:16} {key[1][:24]:24} cov {o['coverage_after']:.3f}→{m['coverage_after']:.3f} "
                        f"kept {kept_share:.3f} glosses {o['glosses_needed_after']}→{m['glosses_needed_after']} "
                        f"(+{m['learning_glosses']} to learn) value left {b}→{a}")
            if a is not None and b is not None:
                gains.append(a - b)
        print("\n" + "\n".join(rows))
        self.assertTrue(gains)
        self.assertGreater(sum(gains) / len(gains), 0, f"value left unknown didn't improve: {gains}")

if __name__ == "__main__":
    unittest.main()
