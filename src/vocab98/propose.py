"""The on-device model as a candidate generator for word swaps (spec §21).

The model only names words; everything else is deterministic. For an
unknown word in its sentence, Apple's model (applefm "alternatives" mode,
3 samples) suggests up to three simple German words each. The proposals
are pooled and normalised by us: one word only, reduced to the base form
with spaCy, capitalised for nouns, attested in German resources, not the
word itself. The pipeline then treats them like thesaurus synonyms: the
reader must know them, our morph table inflects them, and every swap check
plus the agreement check applies. The model never writes grammar.
"""

from __future__ import annotations

import re

from vocab98.apple import AppleFM

INSTRUCTIONS = (
    "You help learners of German. For the given German word in its sentence, suggest up to three very common, "
    "simple German words that mean the same here and could replace it. Each suggestion must be ONE German word in "
    "its dictionary base form (infinitive for verbs, nominative singular for nouns, uninflected base form for "
    "adjectives), the same word type as the given word. Never repeat a suggestion, never suggest the word itself.\n"
    "Example: sentence 'Die Firma erzielte einen hohen Gewinn.', word 'erzielte' (base form erzielen, verb) → "
    "machen, erreichen, bekommen.\n"
    "Example: sentence 'Die Bahn beförderte viele Reisende.', word 'beförderte' (base form befördern, verb) → "
    "bringen, transportieren, fahren."
)
POS_NAME = {"NOUN": "noun", "VERB": "verb", "AUX": "verb", "ADJ": "adjective", "ADV": "adverb"}


class Proposer:
    def __init__(self, res, fm: AppleFM | None = None, samples: int = 3, temperature: float = 0.7):
        self.res, self.fm = res, fm or AppleFM()
        self.samples, self.temperature = samples, temperature
        self.cache: dict[str, list[str]] = {}
        self.raw: dict[str, list[str]] = {}

    def propose(self, key: str, word: str, pos: str, sentence: str) -> list[str]:
        if key in self.cache:
            return self.cache[key]
        prompt = f"Sentence: {sentence}\nWord: {word} (base form {key}, {POS_NAME.get(pos, 'word')})"
        out = self.fm.request(instructions=INSTRUCTIONS, prompt=prompt, mode="alternatives",
                              samples=self.samples, temperature=self.temperature)
        raw = [w for sample in out.get("alternatives", []) for w in sample]
        self.raw[key] = raw
        self.cache[key] = self.normalise(raw, key, pos)
        return self.cache[key]

    def normalise(self, raw: list[str], key: str, pos: str) -> list[str]:
        res, out = self.res, []
        for w in raw:
            w = w.strip().strip(".,;:!?\"'„“")
            if not w or " " in w or not re.fullmatch(r"[^\W\d_]+", w):
                continue
            doc = res.nlp(w)
            lemma = res.modern(doc[0].lemma_) if len(doc) else w
            lemma = lemma[:1].upper() + lemma[1:] if pos == "NOUN" else lemma[:1].lower() + lemma[1:]
            if lemma.lower() == key.lower() or lemma in out:
                continue
            if not (lemma.lower() in res.pack or lemma in res.lemma_zipf or res.zipf_general(lemma) >= 2.5):
                continue
            out.append(lemma)
        return out
