"""A small model as a chooser, not a writer (design §27 item 1, §30).

The statistics stage already finds vetted candidates for an unknown word
(synonyms the reader knows, cognates), inflects them with the morph table
and checks them. What it can't judge well is *sense in context* (Rad →
Fahrrad in a fairy tale about a spinning wheel). Small models are far
better at choosing among options than at writing German, so the model gets
the sentence, the word and the candidates, and must answer with one of
them or NONE: the answer is constrained to that list (FoundationModels: a
dynamic schema with anyOf; Ollama: a JSON-schema enum). The deterministic
checks still run on whatever it picks; NONE means no swap here.

    chooser = Chooser(make("apple"))
    chooser.choose("Sie saß am Rad und spann.", "Rad", ["Fahrrad"])   # → None
"""

from __future__ import annotations

NONE = "NONE"

# Two worked examples (best practice for small models, §27 item 3); neither
# comes from the benchmark texts.
INSTRUCTIONS = (
    "You help a learner of German. You get a German sentence, one word in it, and a short list of "
    "simpler German words. Choose the word from the list that can replace the given word in THIS "
    "sentence without changing what the sentence says. Pay attention to the word's meaning in this "
    "context, not its most common meaning. If no word in the list means the same here, answer NONE.\n\n"
    "Example 1\nSentence: Der Zug verkehrt stündlich zwischen Bonn und Köln.\nWord: verkehren\n"
    "Options: fahren, handeln, NONE\nAnswer: fahren\n\n"
    "Example 2\nSentence: Die Königin saß am Rad und spann bis in die Nacht.\nWord: Rad\n"
    "Options: Fahrrad, NONE\nAnswer: NONE"
)


class Chooser:
    def __init__(self, llm):
        self.llm = llm
        self.cache: dict[tuple, str | None] = {}
        self.calls = 0

    def choose(self, sentence: str, word: str, options: list[str]) -> str | None:
        """One of `options`, or None if the model says none fits."""
        options = list(dict.fromkeys(o for o in options if o and o != NONE))
        if not options:
            return None
        key = (sentence, word, tuple(options))
        if key not in self.cache:
            prompt = f"Sentence: {sentence}\nWord: {word}\nOptions: {', '.join(options + [NONE])}\nAnswer:"
            r = self.llm.request(instructions=INSTRUCTIONS, prompt=prompt, mode="choice",
                                 choices=options + [NONE])
            self.calls += 1
            answer = (r.get("choices") or [None])[0]
            self.cache[key] = answer if answer in options else None
        return self.cache[key]
