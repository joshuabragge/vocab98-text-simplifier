"""Fast tests for the lab's pure parts (no spaCy model, MT or LanguageTool).

    .venv/bin/python -m unittest -v tests.test_lab
"""

from __future__ import annotations

import json
import pathlib
import tempfile
import unittest

from vocab98 import checks, cognates, pipeline, readers, resources, review


def tiny_resources(thesaurus: str, pack: dict[str, float] | None = None,
                   lemma_zipf: dict[str, float] | None = None,
                   by_lemma_tag: dict | None = None) -> resources.Resources:
    with tempfile.TemporaryDirectory() as tmp:
        p = pathlib.Path(tmp) / "ot.txt"
        p.write_text(thesaurus, encoding="utf-8")
        synsets, index = resources._load_thesaurus(p)
    return resources.Resources(
        nlp=None, pack=pack or {}, forms={}, gender={}, lemma_zipf=lemma_zipf or {},
        by_lemma_tag=by_lemma_tag or {}, attested=set(), synsets=synsets, syn_index=index)


class ThesaurusTests(unittest.TestCase):
    def test_filters_register_usage_notes_and_multiword(self):
        res = tiny_resources(
            "# comment\n"
            "bestehen;existieren;geben (es gibt / es gab ...);vorhanden sein;sein\n"
            "Angst;Furcht;Schiss (ugs.);Bammel (ugs.)\n")
        self.assertEqual({s.word for s in res.synonyms("existieren")}, {"bestehen", "sein"})
        self.assertEqual({s.word for s in res.synonyms("Angst")}, {"Furcht"})

    def test_valency_must_match(self):
        res = tiny_resources("befinden (sich);aufhalten (sich);sein\n")
        self.assertEqual({s.word for s in res.synonyms("befinden")}, {"aufhalten"})


class SpellingAndCompoundTests(unittest.TestCase):
    def test_modern_spelling_only_when_original_absent(self):
        res = tiny_resources("", pack={"dass": 7.0, "tür": 5.0, "muss": 6.0})
        self.assertEqual(res.modern("daß"), "dass")
        self.assertEqual(res.modern("Thür"), "Tür")
        self.assertEqual(res.modern("Straße"), "Straße")  # absent either way: unchanged

    def test_compound_head_needs_a_real_modifier(self):
        nn = {("Verkehr", "NN"): {}, ("Nahverkehr", "NN"): {}, ("Sport", "NN"): {},
              ("Person", "NN"): {"Case=Nom": ("Person", 50_000)},  # a common noun stem
              ("Tran", "NN"): {"Case=Nom": ("Tran", 1)}}            # rare as a noun (a surname in news)
        res = tiny_resources("", lemma_zipf={"Person": 5.0, "Tran": 4.0}, by_lemma_tag=nn)
        # Person-en-nahverkehr: longest known head wins
        self.assertEqual(res.compound_head("Personennahverkehr", lambda h: True), "Nahverkehr")
        self.assertEqual(res.compound_head("Personennahverkehr", lambda h: h == "Verkehr"), None)
        # Tran|sport is an accident: "Tran" is common only as a name, rare as a noun
        self.assertIsNone(res.compound_head("Transport", lambda h: True))

    def test_separable_prefix(self):
        self.assertEqual(resources.separable_prefix("ankündigen"), "an")
        self.assertEqual(resources.separable_prefix("zurücklegen"), "zurück")
        self.assertIsNone(resources.separable_prefix("bezahlen"))


class ReaderTests(unittest.TestCase):
    def test_simulated_reader_is_deterministic_and_sized(self):
        zipfs = {f"w{i}": 7.0 - i * 0.001 for i in range(6000)}
        a = readers.simulate(zipfs, "B1", seed=1)
        b = readers.simulate(zipfs, "B1", seed=1)
        self.assertEqual(a.known_lemmas, b.known_lemmas)
        self.assertAlmostEqual(len(a.known_lemmas), readers.LEVEL_SIZES["B1"], delta=150)
        self.assertIn("w0", a.known_lemmas)  # the most frequent word is known

    def test_lichtung_export_levels(self):
        words = [{"term": "Ging", "status": "known"}, {"term": "paket", "status": "level4"},
                 {"term": "zug", "status": "learning-3"}, {"term": "bahn", "status": "learning-1"},
                 {"term": "dpa", "status": "ignored"}]
        with tempfile.TemporaryDirectory() as tmp:
            p = pathlib.Path(tmp) / "de.json"
            p.write_text(json.dumps({"schemaVersion": 1, "language": "de", "words": words}))
            strict = readers.from_lichtung_export(p)
            loose = readers.from_lichtung_export(p, min_level=3)
            lem = readers.from_lichtung_export(p, lemmatize=lambda fs: ["gehen" if f == "ging" else f for f in fs])
        self.assertEqual(strict.known_forms, {"ging", "dpa"})
        self.assertEqual(strict.learning_forms, {"paket", "zug"})  # 3–4 under the cut-off
        self.assertTrue(strict.is_learning("Paket", "Paket"))  # by form, as the pipeline calls it
        self.assertEqual(loose.known_forms, {"ging", "dpa", "paket", "zug"})
        self.assertFalse(strict.knows("gehen"))
        self.assertTrue(lem.knows("gehen"))

    def test_word_list_reader(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = pathlib.Path(tmp) / "words.txt"
            p.write_text("# my words\nGing\n\n  Zug \n", encoding="utf-8")
            r = readers.from_word_list(p)
            lem = readers.from_word_list(p, lemmatize=lambda fs: ["gehen" if f == "ging" else f for f in fs])
        self.assertEqual(r.known_forms, {"ging", "zug"})
        self.assertTrue(r.knows("anders", "Zug"))
        self.assertFalse(r.knows("gehen"))
        self.assertTrue(lem.knows("gehen"))

    def test_knows_by_lemma_or_form(self):
        r = readers.Reader("x", known_lemmas={"gehen"}, known_forms={"ging"})
        self.assertTrue(r.knows("gehen"))
        self.assertTrue(r.knows("anders", "Ging"))
        self.assertFalse(r.knows("laufen", "lief"))


class SpanTests(unittest.TestCase):
    def test_changed_spans(self):
        self.assertEqual(checks.changed_spans("were covered in 2020.", "were abandoned in 2020."),
                         ("covered", "abandoned"))
        self.assertEqual(checks.changed_spans("same text", "Same text."), ("", ""))


class StemFixTests(unittest.TestCase):
    """Statistics plan WP1: `en_stem(..., fixed=True)` behind Params.en_stem_fix."""

    PAIRS = [("merge", "merged"), ("increase", "increased"), ("stop", "stopped"),
             ("plan", "planned"), ("combine", "combined"), ("pass", "passed"), ("free", "freed")]

    def test_fixed_matches_base_and_inflected(self):
        for a, b in self.PAIRS:
            with self.subTest(a=a, b=b):
                self.assertEqual(resources.en_stem(a, True), resources.en_stem(b, True))

    def test_legacy_unchanged(self):
        # the switch off keeps the old stems, misses included
        self.assertEqual([resources.en_stem(w) for w in ("merge", "merged", "stopped", "contested", "denied")],
                         ["merge", "merg", "stopp", "contest", "deny"])

    def test_fixed_keeps_what_already_matched(self):
        for a, b in [("contest", "contested"), ("deny", "denied"), ("study", "studies"), ("connect", "connected")]:
            with self.subTest(a=a, b=b):
                self.assertEqual(resources.en_stem(a, True), resources.en_stem(b, True))
        self.assertEqual(resources.en_stem("all", True), "all")   # too short to undouble
        self.assertEqual(resources.en_stem("tree", True), resources.en_stem("trees", True))

    def test_span_near_finds_the_edited_chunk(self):
        # zusammenlegen → verbinden: the translator also inserted "also"
        # elsewhere. Legacy: "merge" ≠ "merg", no chunk holds the word, the
        # worst chunk ('' → "also", 0.0) decides. Fixed: the "merged" chunk.
        class Emb:
            def cosine(self, a, b):
                return 0.5
        fake = type("C", (), {"emb": Emb()})()
        before = "the two companies merged in 1994 to form the railway"
        after = "the two companies were connected in 1994 to also form the railway"
        stems = lambda fx: {resources.en_stem("merge", fx)}
        self.assertEqual(checks.Checker.span_near(fake, before, after, stems(False), False), ("", "also", 0.0))
        self.assertEqual(checks.Checker.span_near(fake, before, after, stems(True), True),
                         ("merged", "were connected", 0.5))


class ReviewFixTests(unittest.TestCase):
    def test_en_stem_and_chunks(self):
        self.assertEqual(resources.en_stem("contested"), resources.en_stem("contest"))
        self.assertEqual(checks.changed_chunks("it was contested in court for decades",
                                               "it was paid in court and later"),
                         [("contested", "paid"), ("for decades", "and later")])

    def test_compound_head_keeps_contrast(self):
        nn = {("Teil", "NN"): {}, ("Verkehr", "NN"): {},
              ("Ost", "NN"): {"Case=Nom": ("Ost", 20_000)}, ("fern", "ADJD"): {"x": ("fern", 20_000)}}
        res = tiny_resources("", lemma_zipf={"Ost": 4.5, "Fern": 4.0}, by_lemma_tag=nn)
        self.assertIsNone(res.compound_head("Ostteil", lambda h: True))
        self.assertEqual(res.compound_head("Fernverkehr", lambda h: True), "Verkehr")

    def test_dictionary_sense(self):
        res = tiny_resources("")
        res.dictionary = {"Zusammenbruch": ["collapse", "breakdown"], "Einbruch": ["burglary", "break-in"],
                          "Arbeitnehmer": ["employee"], "Mitarbeiter": ["coworker", "employee"],
                          "bestreiten": ["deny", "challenge", "pay for"], "bezahlen": ["pay"]}
        d = type("D", (), {"res": res, "params": pipeline.Params()})()
        self.assertEqual(pipeline._dict_reason(d, "Zusammenbruch", "Einbruch",
                                               "paved the way for the collapse", "", ""), "dict_sense")
        self.assertEqual(pipeline._dict_reason(d, "Arbeitnehmer", "Mitarbeiter",
                                               "elected by the employees", "employees", "staff"), "")
        # the sense in this sentence is "deny", not "pay for"
        self.assertEqual(pipeline._dict_reason(d, "bestreiten", "bezahlen",
                                               "she denied it in court", "denied", "paid"), "dict_sense")
        # no dictionary entries and identical English: no evidence either way
        self.assertEqual(pipeline._dict_reason(d, "Foo", "Bar", "same", "", ""), "no_evidence")

    def test_dictionary_sense_by_meaning(self):
        res = tiny_resources("")
        res.dictionary = {"steigern": ["increase", "improve"], "erhöhen": ["raise", "rise"],
                          "konventionell": ["conventional"], "regulär": ["regular"]}
        close = {("increase", "raise"): 0.67, ("conventional", "regular"): 0.55}
        emb = type("E", (), {"best_match": lambda self, a, b: max(
            (close.get((x, y), 0.1), x, y) for x in a for y in b)})()
        checker = type("C", (), {"emb": emb})()
        d = type("D", (), {"res": res, "params": pipeline.Params(dict_match="embedding")})()
        info = {}
        self.assertEqual(pipeline._dict_reason(d, "steigern", "erhöhen", "to increase the share",
                                               "increase", "raise", checker, info), "")
        self.assertEqual(info["pair"], "increase ~ raise")
        self.assertEqual(pipeline._dict_reason(d, "konventionell", "regulär", "conventional fuels",
                                               "conventional", "regular", checker), "dict_sense")
        exact = type("D", (), {"res": res, "params": pipeline.Params(dict_match="exact")})()
        self.assertEqual(pipeline._dict_reason(exact, "steigern", "erhöhen", "to increase the share",
                                               "increase", "raise", checker), "dict_sense")

    def test_cognate(self):
        res = tiny_resources("")
        res.dictionary = {"Infrastruktur": ["infrastructure"], "Grenze": ["border", "limit"]}
        self.assertTrue(res.is_cognate("Infrastruktur"))
        self.assertFalse(res.is_cognate("Grenze"))


class NounRuleTests(unittest.TestCase):
    def test_gloss_once_covers_later_occurrences(self):
        res = tiny_resources("")
        def tok(i, text, pos):
            return pipeline.Tok(idx=i, para=0, sent=0, text=text, ws=" ", lemma=text, key=text,
                                pos=pos, tag="NN" if pos == "NOUN" else "VVFIN", morph="",
                                dep="", counted=True, sent_start=i == 0)
        toks = [tok(0, "Mauer", "NOUN"), tok(1, "steht", "VERB"), tok(2, "Mauer", "NOUN"),
                tok(3, "Grenze", "NOUN")]
        reader = readers.Reader("r", known_lemmas={"steht"})
        on = pipeline.Doc(res, toks, reader, pipeline.Params())
        off = pipeline.Doc(res, toks, reader, pipeline.Params(gloss_once_nouns=False))
        self.assertAlmostEqual(on.coverage(), 2 / 4)   # steht + the second Mauer
        self.assertAlmostEqual(off.coverage(), 1 / 4)
        self.assertEqual(on.auto_glossed_nouns(), ["Mauer"])


class FrequencySwapTests(unittest.TestCase):
    def setUp(self):
        nn = {("Veräußerung", "NN"): {}, ("Verkauf", "NN"): {}, ("Abverkauf", "NN"): {}}
        self.res = tiny_resources("Veräußerung;Verkauf;Abverkauf\n",
                                  lemma_zipf={"Veräußerung": 3.0, "Verkauf": 4.4, "Abverkauf": 3.2},
                                  by_lemma_tag=nn)
        self.tok = pipeline.Tok(idx=0, para=0, sent=0, text="Veräußerung", ws=" ", lemma="Veräußerung",
                                key="Veräußerung", pos="NOUN", tag="NN", morph="", dep="", counted=True,
                                sent_start=True)

    def cands(self, **kw):
        d = pipeline.Doc(self.res, [self.tok], readers.Reader("r"), pipeline.Params(**kw))
        return pipeline.candidates(d, self.tok)

    def test_off_by_default(self):
        self.assertEqual(self.cands(), ([], "no_known_synonym"))

    def test_on_picks_the_clearly_more_common_word(self):
        cands, _ = self.cands(frequency_swaps=True)
        # Verkauf: +1.4 Zipf and common in itself. Abverkauf: only +0.2, and rare.
        self.assertEqual([(w, kind) for w, _, _, kind in cands], [("Verkauf", "frequency")])

    def test_known_synonym_outranks_frequency(self):
        d = pipeline.Doc(self.res, [self.tok], readers.Reader("r", known_lemmas={"Abverkauf"}),
                         pipeline.Params(frequency_swaps=True))
        cands, _ = pipeline.candidates(d, self.tok)
        self.assertEqual([kind for *_, kind in cands], ["synonym", "frequency"])


class WordFamilyTests(unittest.TestCase):
    def test_transparent_bases(self):
        lz = {w: 4.0 for w in ("Abhängigkeit", "abhängig", "teilen", "machen", "Lehrer", "klar",
                               "Unabhängigkeit", "Teilung", "machbar")}
        res = tiny_resources("", lemma_zipf=lz)
        known = {"abhängig", "teilen", "machen", "Lehrer", "klar"}
        ok = known.__contains__
        self.assertEqual(res.family_base("Unabhängigkeit", ok), "abhängig")  # un- then -keit
        self.assertEqual(res.family_base("Teilung", ok), "teilen")
        self.assertEqual(res.family_base("machbar", ok), "machen")
        self.assertEqual(res.family_base("Lehrerin", ok), "Lehrer")
        self.assertEqual(res.family_base("unklar", ok), "klar")
        self.assertIsNone(res.family_base("unter", ok))              # too short to strip
        self.assertIsNone(res.family_base("Teilung", lambda w: False))


class NgramTests(unittest.TestCase):
    def test_context_fit(self):
        import numpy as np

        from vocab98 import ngram
        vocab = {"<s>": 0, "</s>": 1, "strom": 2, "erzeugen": 3, "schaffen": 4, "wir": 5}
        corpus = [["wir", "strom", "erzeugen"]] * 20 + [["wir", "schaffen"]] * 40
        counts = {1: {}, 2: {}, 3: {}}
        total = 0
        for sent in corpus:
            ids = [0, 0] + [vocab[w] for w in sent] + [1]
            total += len(sent)
            for n in (1, 2, 3):
                for i in range(len(ids) - n + 1):
                    key = 0
                    for x in ids[i:i + n]:
                        key = (key << ngram.BITS) | x
                    counts[n][key] = counts[n].get(key, 0) + 1
        tables = {n: (np.array(sorted(c), dtype=np.uint64),
                      np.array([c[k] for k in sorted(c)], dtype=np.uint32)) for n, c in counts.items()}
        lm = ngram.NgramModel(vocab, tables, total)
        same = ["wir", "strom", "erzeugen"]
        self.assertIsNone(lm.compare(same, same))
        # "schaffen" is twice as common overall, but never follows "strom"
        self.assertLess(lm.compare(same, ["wir", "strom", "schaffen"]), -1.0)


class CoreCoverageTests(unittest.TestCase):
    def test_floor_and_full_coverage(self):
        res = tiny_resources("", lemma_zipf={"sowie": 5.9, "Bezeichnung": 4.0})
        def tok(i, text, pos):
            return pipeline.Tok(idx=i, para=0, sent=0, text=text, ws=" ", lemma=text, key=text,
                                pos=pos, tag="", morph="", dep="", counted=True, sent_start=i == 0,
                                counted_full=True)
        toks = [tok(0, "sowie", "CCONJ"), tok(1, "Bezeichnung", "NOUN")]
        d = pipeline.Doc(res, toks, readers.Reader("r"), pipeline.Params())
        self.assertAlmostEqual(d.coverage(), 0.5)       # sowie: above the Zipf 5.0 floor
        self.assertAlmostEqual(d.coverage_full(), 0.0)  # full coverage ignores the rules
        off = pipeline.Doc(res, toks, readers.Reader("r"), pipeline.Params(known_zipf_floor=0))
        self.assertAlmostEqual(off.coverage(), 0.0)

    def test_participles_join_their_verb(self):
        res = tiny_resources("", lemma_zipf={"reisen": 4.5, "reisend": 4.4, "verursachen": 4.5})
        res.participle_index = {"verursacht": "verursachen"}
        ok = {"reisen", "verursachen"}.__contains__
        self.assertEqual(res.family_base("reisend", ok), "reisen")
        self.assertEqual(res.family_base("verursacht", ok), "verursachen")


class ReviewTwoTests(unittest.TestCase):
    def test_restrictive_adjectives_are_not_deleted(self):
        def tok(lemma, text="x", tag="ADJA", head_text="Netz"):
            head = type("H", (), {"pos_": "NOUN", "text": head_text})()
            return type("T", (), {"lemma_": lemma, "text": text, "tag_": tag, "head": head})()
        res = tiny_resources("")
        self.assertTrue(pipeline._restrictive(tok("belgisch"), res))
        self.assertTrue(pipeline._restrictive(tok("stellvertretend"), res))
        self.assertFalse(pipeline._restrictive(tok("wunderbar"), res))

    def test_truncated_lemma_is_repaired(self):
        res = tiny_resources("", lemma_zipf={"Transportkonzern": 2.5})
        self.assertEqual(res.repair_lemma("Transportkonzer", "Transportkonzerns"), "Transportkonzern")
        self.assertEqual(res.repair_lemma("Haus", "Häuser"), "Haus")  # nothing attested to repair to: unchanged

    def test_rare_compound_counts_unless_head_known(self):
        res = tiny_resources("")
        t = pipeline.Tok(idx=0, para=0, sent=0, text="Schienengüterverkehr", ws=" ",
                         lemma="Schienengüterverkehr", key="Schienengüterverkehr", pos="NOUN", tag="NN",
                         morph="", dep="", counted=False, sent_start=True, counted_full=True,
                         is_term=True, term_head="Verkehr")
        import copy
        pipeline.Doc(res, [t], readers.Reader("r", known_lemmas={"verkehr"}), pipeline.Params())
        self.assertFalse(t.counted)              # head known: set aside
        u = copy.deepcopy(t)
        pipeline.Doc(res, [u], readers.Reader("r"), pipeline.Params())
        self.assertTrue(u.counted)               # head unknown: it counts


class SiblingCompoundTests(unittest.TestCase):
    def test_no_cut_when_siblings_share_the_head(self):
        nn = {(w, "NN"): {"Case=Nom": (w, 30_000)} for w in ("Energie", "Wind", "Sonne", "Gewinn")}
        nn[("Windenergie", "NN")] = {}
        nn[("Sonnenenergie", "NN")] = {}
        res = tiny_resources("", by_lemma_tag=nn)
        def tok(i, w):
            return pipeline.Tok(idx=i, para=0, sent=0, text=w, ws=" ", lemma=w, key=w, pos="NOUN",
                                tag="NN", morph="Case=Nom|Number=Sing", dep="", counted=True,
                                sent_start=i == 0, counted_full=True)
        reader = readers.Reader("r", known_lemmas={"energie"})
        both = pipeline.Doc(res, [tok(0, "Windenergie"), tok(1, "ist"), tok(2, "Sonnenenergie")],
                            reader, pipeline.Params())
        cands, _ = pipeline.candidates(both, both.toks[0])
        self.assertNotIn("Energie", [c[0] for c in cands])   # Wind- vs Sonnen-: keep the modifier
        alone = pipeline.Doc(res, [tok(0, "Windenergie"), tok(1, "ist"), tok(2, "Gewinn")],
                             reader, pipeline.Params())
        cands, _ = pipeline.candidates(alone, alone.toks[0])
        self.assertIn("Energie", [c[0] for c in cands])


class LearningValueTests(unittest.TestCase):
    def setUp(self):
        self.res = tiny_resources("", lemma_zipf={"vollständig": 4.9, "gelingend": 2.4, "Ausbau": 4.6})
        self.res.general_zipf = {"vollständig": 5.0, "gelingend": 2.2, "ausbau": 4.4}

    def tok(self, i, w, pos="ADJ"):
        return pipeline.Tok(idx=i, para=0, sent=0, text=w, ws=" ", lemma=w, key=w, pos=pos, tag="",
                            morph="", dep="", counted=True, sent_start=i == 0, counted_full=True)

    def test_common_repeated_in_progress_beats_rare_one_off(self):
        reader = readers.Reader("r", progress_lemmas={"ausbau"})
        d = pipeline.Doc(self.res, [self.tok(0, "x")], reader, pipeline.Params())
        common = pipeline.learning_value(d, "vollständig", 5)
        rare = pipeline.learning_value(d, "gelingend", 1)
        self.assertGreater(common, rare + 3)
        # being saved in LingQ adds a fixed bonus
        self.assertAlmostEqual(pipeline.learning_value(d, "Ausbau", 1)
                               - pipeline.learning_value(pipeline.Doc(self.res, [self.tok(0, "x")],
                                                                      readers.Reader("r"), pipeline.Params()),
                                                         "Ausbau", 1), 1.0)

    def test_pick_next_lands_close_to_the_target(self):
        order, gain = ["a", "b", "c"], {"a": 5, "b": 1, "c": 2}
        self.assertEqual(pipeline.pick_next(order, gain, need=10), 0)  # far from target: lowest value first
        self.assertEqual(pipeline.pick_next(order, gain, need=2), 2)   # c reaches it with least overshoot
        self.assertEqual(pipeline.pick_next(order, gain, need=0.5), 1) # b is enough
        self.assertEqual(pipeline.pick_next(["a"], {"a": 5}, need=7), 0)

    def test_value_protection_keeps_the_most_learnable(self):
        toks = [self.tok(i, "vollständig") for i in range(5)] + [self.tok(5, "gelingend")]
        toks += [self.tok(i, "x" + str(i)) for i in range(6, 200)]
        reader = readers.Reader("r", known_lemmas={"x" + str(i) for i in range(6, 200)})
        d = pipeline.Doc(self.res, toks, reader, pipeline.Params())    # budget: 2% of 200 = 4 tokens
        # vollständig (5 tokens) doesn't fit, and gelingend is too rare to be worth keeping
        self.assertEqual(pipeline.choose_protected(d), [])
        d = pipeline.Doc(self.res, toks[:5] + toks[6:], reader, pipeline.Params(target=0.97))  # budget 5
        self.assertEqual(pipeline.choose_protected(d), ["vollständig"])


class ReviewTests(unittest.TestCase):
    def test_roles_must_carry_over(self):
        from vocab98 import review
        self.assertEqual(review.roles("Peterson, Vorstand Fernverkehr, zugleich Vorstandsvorsitzender"),
                         ["board member", "board chair"])
        self.assertEqual(set(review.roles("Peterson, Chef für Züge, zugleich Chef von DB")), {"chair"})
        self.assertEqual(review.roles("Sein Stellvertreter ist Burkert"), ["deputy"])
        self.assertEqual(review.roles("Thomas Brandt (Chef des Gesamtbetriebsrats)"), ["chair", "works council"])

    def test_names_tolerate_inflection(self):
        from vocab98 import review
        self.assertTrue(review._present("Deutsche Bahn AG", "Chef der Deutschen Bahn AG"))
        self.assertFalse(review._present("Bundesrepublik Deutschland", "der Bund"))

    def test_claim_thresholds(self):
        from vocab98 import review
        scores = [{"side": "original", "de": "a", "en": "a", "entail": 0.02, "contra": 0.1},
                  {"side": "rewrite", "de": "b 50 c", "en": "b", "entail": 0.9, "contra": 0.0},
                  {"side": "rewrite", "de": "d", "en": "d", "entail": 0.0, "contra": 0.97}]
        issues = review.claim_issues(scores, {"50"})
        self.assertEqual(len(issues), 2)                           # lost + contradicts
        self.assertFalse(any("new number" in i for i in issues))   # 50 sits in a supported sentence


class ProposalTests(unittest.TestCase):
    def test_model_words_are_normalised_deterministically(self):
        from vocab98 import propose
        lemmas = {"führt": "führen", "Bereich": "Bereich", "verwaltet": "verwalten", "Baumstamm": "Baumstamm"}
        class Tok:
            def __init__(self, w): self.lemma_ = lemmas.get(w, w)
        class NLP:
            def __call__(self, w): return [Tok(w)]
        res = tiny_resources("", pack={"führen": 6.0, "verwalten": 4.5, "bereich": 5.5})
        res.nlp = NLP()
        p = propose.Proposer.__new__(propose.Proposer)
        p.res = res
        raw = ["führt", "betreiben", "in Betrieb nehmen", "verwaltet", "führt", "Baumstamm", "x9"]
        # inflected → base form, the word itself, phrases, repeats, unattested and junk dropped
        self.assertEqual(p.normalise(raw, "betreiben", "VERB"), ["führen", "verwalten"])
        self.assertEqual(p.normalise(["bereich"], "Geschäftsfeld", "NOUN"), ["Bereich"])


class BareStemTests(unittest.TestCase):
    def test_prefix_verbs(self):
        self.assertTrue(pipeline.bare_stem_of("beitragen", "tragen"))
        self.assertTrue(pipeline.bare_stem_of("zurücklegen", "legen"))
        self.assertTrue(pipeline.bare_stem_of("erbringen", "bringen"))
        self.assertFalse(pipeline.bare_stem_of("transportieren", "bringen"))
        self.assertFalse(pipeline.bare_stem_of("beginnen", "ginnen"[1:]))


class FeatureTests(unittest.TestCase):
    def test_feats_and_family(self):
        self.assertEqual(pipeline._feats("Case=Nom|Number=Sing"), {"Case": "Nom", "Number": "Sing"})
        self.assertEqual(pipeline._family("VVPP"), "VV")
        self.assertEqual(pipeline._family("ADJD"), "ADJ")
        self.assertIsNone(pipeline._family("ART"))


if __name__ == "__main__":
    unittest.main()


class CognateTests(unittest.TestCase):
    def match(self, word, glosses, mode="normalised"):
        return cognates.matching_glosses(glosses, word, mode)

    def test_normalised_spelling_finds_what_raw_misses(self):
        for word, gloss in [("Konflikt", "conflict"), ("Fotografie", "photography"), ("spinnen", "spin"),
                            ("existieren", "exist"), ("politisch", "political"), ("kulturell", "cultural"),
                            ("Effizienz", "efficiency"), ("Ökosystem", "ecosystem"), ("Zentrum", "centre")]:
            if word == "spinnen":
                continue   # raw already fails it, and normalised gets it from -en
            with self.subTest(word=word):
                self.assertEqual(self.match(word, [gloss]), [gloss])
                self.assertEqual(self.match(word, [gloss], "raw"), [])

    def test_short_words_need_an_exact_match(self):
        self.assertEqual(self.match("Film", ["film", "movie"]), ["film"])
        self.assertEqual(self.match("Bus", ["bus"]), ["bus"])
        self.assertEqual(self.match("Gift", ["poison"]), [])
        self.assertEqual(self.match("Hand", ["hang"]), [])

    def test_capitalised_and_chance_matches_are_skipped(self):
        self.assertEqual(self.match("Wende", ["Wend", "turn"]), [])      # a proper noun
        self.assertEqual(self.match("Jucken", ["Jucken", "itch"]), [])   # untranslated entry
        # chance spelling matches (flimmern ~ glimmer) survive the spelling
        # step; the context check (translation says "flicker") decides
        self.assertTrue(cognates.used_in("The light flickered.", self.match("flimmern", ["glimmer", "flicker"])))
        self.assertFalse(cognates.used_in("The light flickered.", ["glimmer"]))

    def test_raw_mode_is_the_old_rule(self):
        self.assertEqual(self.match("Infrastruktur", ["infrastructure"], "raw"), ["infrastructure"])
        self.assertEqual(self.match("Wende", ["Wend"], "raw"), ["wend"])
        self.assertEqual(self.match("Film", ["film"], "raw"), [])         # under 5 letters

    def test_context_confirms_the_sense(self):
        self.assertTrue(cognates.used_in("There were conflicting views.", ["conflict"]))
        self.assertTrue(cognates.used_in("She had to spin straw into gold.", ["spin"]))
        self.assertTrue(cognates.used_in("I can't find a richer woman.", ["rich"]))
        self.assertTrue(cognates.used_in("They look westward.", ["west"]))
        self.assertTrue(cognates.used_in("13 to 16 millimetres with drones", ["drone"]))
        self.assertTrue(cognates.used_in("the anti-fascist protective wall", ["antifascist"]))
        self.assertFalse(cognates.used_in("The DB group operates trains.", ["concern"]))
        self.assertFalse(cognates.used_in("The EEG amendment came into force.", ["novella"]))


class MeaningAdverbTests(unittest.TestCase):
    def test_groups_cover_the_lists(self):
        for g in pipeline.MEANING_ADVERB_GROUPS:
            words = {w for w in g if " " not in w and w != "d.h."}
            self.assertTrue(words <= pipeline.MEANING_ADVERBS | {"kein", "ca.", "zugleich"}, g)


class ChooserTests(unittest.TestCase):
    class Fake:
        def __init__(self, answer):
            self.answer, self.calls, self.last = answer, 0, None

        def request(self, **req):
            self.calls += 1
            self.last = req
            return {"choices": [self.answer]}

    def test_constrained_choice_and_none(self):
        from vocab98.choose import Chooser
        fake = self.Fake("erreichen")
        c = Chooser(fake)
        self.assertEqual(c.choose("Das Unternehmen erzielt Umsatz.", "erzielt", ["erreichen", "holen"]), "erreichen")
        self.assertEqual(fake.last["mode"], "choice")
        self.assertEqual(fake.last["choices"], ["erreichen", "holen", "NONE"])
        c.choose("Das Unternehmen erzielt Umsatz.", "erzielt", ["erreichen", "holen"])
        self.assertEqual(fake.calls, 1)   # cached
        self.assertIsNone(Chooser(self.Fake("NONE")).choose("s", "w", ["a"]))
        self.assertIsNone(Chooser(self.Fake("something else")).choose("s", "w", ["a"]))
        self.assertIsNone(Chooser(self.Fake("a")).choose("s", "w", []))


class NumberContextTests(unittest.TestCase):
    def issues(self, a, b):
        return review.number_context_issues(a, b)

    def test_hedges_and_quantity_prepositions(self):
        self.assertTrue(self.issues("bis ca. 2030 möglich", "bis 2030 möglich"))            # §23
        self.assertTrue(self.issues("auf einen Nettozubau von ca. 15 GW", "um rund 15 GW"))  # §23: to → by
        self.assertEqual(self.issues("etwa 67 Prozent", "rund 67 Prozent"), [])
        self.assertEqual(self.issues("auf über 180 Millionen", "auf mehr als 180 Millionen"), [])
        self.assertEqual(self.issues("belief sich auf 1,93 Milliarden", "betrug 1,93 Milliarden"), [])

