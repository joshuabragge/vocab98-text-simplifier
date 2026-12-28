import types
import unittest

from vocab98.resources import Synonym
from vocab98.sources import dictionary


def doc(known, **res):
    r = types.SimpleNamespace(**res)
    return types.SimpleNamespace(res=r, reader=types.SimpleNamespace(knows=lambda w, f=None: w in known))


class DictionarySourceTests(unittest.TestCase):
    def test_invdict_ranks_by_shared_glosses_and_keeps_gender(self):
        glosses = {"Verkehr": ["traffic", "transport"], "Transport": ["transport"], "Ampel": ["traffic light"],
                   "Handel": ["traffic", "transport"], "Fracht": ["transport"]}
        gender = {"Verkehr": "m", "Transport": "m", "Handel": "m", "Fracht": "f"}
        d = doc(set(glosses), dictionary=glosses, glosses=lambda w: glosses.get(w, []), gender=gender,
                zipf_lemma=lambda w: 4.0)
        t = types.SimpleNamespace(key="Verkehr")
        self.assertEqual(dictionary.invdict(d, t), ["Handel", "Transport"])

    def test_compound_swaps_one_part_and_needs_an_attested_word(self):
        syns = {"Verkehr": [Synonym("Transport", frozenset())], "Bahn": [Synonym("Zug", frozenset())]}
        d = doc({"Bahntransport"}, compound_head=lambda w, ok: "Verkehr", synonyms=lambda w: syns.get(w, []),
                lemma_zipf={"Bahntransport": 2.0}, zipf_lemma=lambda w: 2.0)
        t = types.SimpleNamespace(key="Bahnverkehr")
        self.assertEqual(dictionary.compound(d, t), ["Bahntransport"])


if __name__ == "__main__":
    unittest.main()
