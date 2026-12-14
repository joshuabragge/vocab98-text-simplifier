# Gold set

Hand-labelled (before, after) sentence pairs: changes the pipeline or a
model actually made, read one by one. `scripts/gold_eval.py` runs them
through the deterministic gates and reports how many wrong changes the
gates catch and how many good ones they wrongly reject (design §32).

`sentence-pairs.jsonl`, one pair per line:

| Field | Meaning |
|---|---|
| `id` | `rt-NN` round trip / model sentence, `sw-NN` statistics-stage word edit |
| `text` | the lab text it came from |
| `stage` | what produced it (`round_trip:ct2-int8`, `model:qwen3-8b`, `statistics:synonym`, …) |
| `before`, `after` | the sentence before and after the change |
| `verdict` | `good`, `wrong` or `borderline` |
| `issue` | for wrong and borderline: what's wrong, in a few words |
| `labelled_by` | who read it |

**Labelling rules.** *Wrong*: the after-sentence says something the
before-sentence doesn't (a fact, a relation, a time, a hedge, a mood), or
it isn't correct German. *Borderline*: correct and faithful, but with a
loss a careful reader would notice (a pronoun's gender, a dropped
qualifier, a shift in register). *Good*: correct German, same meaning;
simpler wording doesn't count against it.

The first 110 pairs were labelled by Claude while reading benchmark output
(the verdicts in design §15–31); the maintainer hasn't reviewed them yet.
Add pairs whenever changes get read, and mark who labelled them.

**Caveats.** (1) Selection bias: most pairs are changes the gates of the
time *accepted*, so those gates pass them by construction; to score the
older gates fairly, add candidates they *rejected*, labelled. (2) A
`sw-` pair's after-sentence carries every statistics edit made in that
sentence, not only the named one (sw-00 also lost *fünfjährigen*).

**Licence of the sentences:** excerpts from the German Wikipedia articles
„Deutsche Bahn“, „Energiewende in Deutschland“, „Berliner Mauer“ and
„Westliche Honigbiene“ (CC BY-SA 4.0, Wikipedia contributors), and from
Kafka's *Die Verwandlung* and the Grimms' *Rumpelstilzchen* (public
domain), with the pipeline's or a model's rewrites of them. This file is
CC BY-SA 4.0; the repository's code is MIT.
