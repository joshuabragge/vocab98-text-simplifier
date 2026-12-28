"""Experiment (statistics plan WP7): how much could rewriting light-verb
constructions (in Betrieb nehmen, zur Verfügung stellen) buy at most?

A construction is a light verb with a noun object or a preposition + noun
under it. Counts only; prints the constructions that hold an unknown word
(text words, not the reader's list).
"""

from vocab98 import paths, pipeline, readers, resources

LIGHT = {"bringen", "kommen", "stellen", "nehmen", "setzen", "ziehen", "finden", "stehen", "geben",
         "treffen", "leisten", "führen", "ausüben", "erheben", "gelangen", "geraten", "halten"}


def main() -> None:
    res = resources.load()
    reader = readers.load(res, str(paths.DATA / "de.json"), 3)
    p = pipeline.Params()
    total_found = total_unknown = total_tokens = 0
    for tp in sorted((paths.DATA / "texts").glob("*.txt")):
        paras = [x for x in tp.read_text(encoding="utf-8").splitlines() if x.strip()]
        d = pipeline.Doc(res, pipeline.analyse(res, paras, p), reader, p)
        base, unknown = 0, set()
        for para in paras:
            doc = res.nlp(para)
            for v in doc:
                if v.lemma_ not in LIGHT or v.pos_ != "VERB":
                    continue
                for c in v.children:
                    noun = c if c.pos_ == "NOUN" and c.dep_ == "oa" else next(
                        (g for g in c.children if g.pos_ == "NOUN"), None) if c.pos_ == "ADP" else None
                    if noun is None or res.bigram(noun.text, v.text) + res.bigram(c.text, noun.text) < 3:
                        continue
                    total_found += 1
                    bad = [t for t in (d.toks[base + v.i], d.toks[base + noun.i]) if t.counted and not d.known(t)]
                    if bad:
                        unknown.update(t.idx for t in bad)
                        print(f"  {tp.stem}: {c.text} … {v.lemma_} ({len(bad)} unknown)")
            base += len(doc)
        total_unknown += len(unknown)
        total_tokens += len(d.counted())
    print(f"{total_found} attested constructions; {total_unknown} unknown tokens in them, "
          f"{100 * total_unknown / total_tokens:.2f} points of {total_tokens} counted tokens at most")


if __name__ == "__main__":
    main()
