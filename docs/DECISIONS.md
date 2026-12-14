# Decisions

Cross-cutting decisions with their rationale. Experiment-level choices and
their evidence live in `design.md`, in the dated section where they were
made; this file is for the calls that shape everything else.

---

**Statistics first, models last, code owns the loop.**
Why: models were measured and found to drift on facts and roles (§17–19),
while deterministic checks are cheap, explainable and run anywhere. A model
may propose candidates; the gate funnel decides, and coverage is always
counted by code. Date: 2026-12-13 (§1, §20).

**Core coverage is reported next to full coverage.**
Why: the 98% research measured comprehension against rare words; a
learner's real gap is mostly common words. Names, numbers, acronyms and rare
terms are set aside; cognates, word families and very common words count as
known. Every rule is a switch and full coverage is always reported. Date:
2026-12-13 (§14, §15).

**The 2% learning budget is spent on purpose.**
Why: pushing a 97% text to 100% removes the words worth learning. Unknown
words get a learning value; the most valuable stay and are glossed, edits go
to the least valuable first. Date: 2026-12-13 (§16).

**The on-device foundation is statistics, then round-trip translation.**
Why: on the same article it matched Apple's on-device model's coverage with
fewer errors and in a fifth of the time, with no generative model (§22).
Anchoring and an independent translator close the round trip's known
failure (§23). Generative models (Apple, open 8B, cloud) sit on top behind
the same gates. Date: 2026-12-13.

**A cloud model is the interim for large gaps; all-local is the goal.**
Why: only a strong model has closed a 15-point gap so far (§17–18).
Date: 2026-12-13.

**Licence: MIT for code; data stays with its sources.**
Why: simplest permissive licence; the corpora, thesaurus and dictionaries
(CC BY, CC BY-SA, LGPL) are downloaded by `setup_data.sh`, not bundled, so
the code licence doesn't need to accommodate them. Date: 2026-12-13.

**Every component must give the same output for the same input, whatever
else is in the batch.**
Why: int8 CTranslate2 paraphrased the same sentence differently depending
on which sentences shared its batch (3 of 12 identical alone vs batched),
so two runs of one article differed (17 vs 13 sentences) and no comparison
between settings could be trusted. A new model or speed-up is checked for
this before it's benchmarked: run a sample alone, batched and reversed.
Date: 2026-12-13 (§23).

**The round-trip paraphraser runs CTranslate2 float32 by default.**
Why: PyTorch's output (12–13 of 13 sentences identical) at 1.8× the
original pipeline's speed; int8 was smaller but slower on Apple silicon,
batch-dependent, and let 6 wrong sentences of 22 through against 1 of 16.
Size matters for shipping on iOS; revisit then. Date: 2026-12-13 (§23).
