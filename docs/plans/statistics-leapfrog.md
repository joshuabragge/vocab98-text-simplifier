# Statistics stage: review and plan for a leapfrog

Status: proposal, no code. For review, design and implementation.

Date: 2026-12-15 (revised the same day after review: corrected counts,
gate conversion rate, deletions, labels; see the PR thread). Basis: repository at the initial public release
(`74605d4`), the latest recorded benchmark (`2026-12-14-015725-3a12882`),
the attempt logs of that run, the gold set (`benchmarks/gold/sentence-pairs.jsonl`),
and a read-only probe of the lexical resources already in `data/raw`.
All numbers below are counts from those sources or from that probe. The
probe's potential numbers were meant as upper bounds before any semantic
precision loss; they were not read edit by edit, and §2.4 explains why they
are too high.

**Second revision (2026-12-23).** Checked against the code, the gold pairs,
the latest run file and `design.md`. What changed: a measurement step (WP0)
now comes first; several findings about the current gates were out of date
or wrong (deletions, cognates, the n-gram check, the reader model,
parentheticals); the WP2 ceiling is overstated; a gender package (WP10) is
added. Not re-run: the pipeline itself, the attempt logs (not in the repo)
and the supply probe, so §2.2–§2.4 counts are as first reported.

---

## 1. Summary

The statistics stage is well built, and small: in the latest maintainer run
it adds about 1 point of core coverage per text on average (0.0 to 1.7).
This plan does not yet show a leapfrog. At the conversion measured below,
its largest new supply source (WP2) is worth roughly half a point per text
or less (inferred: 15–20 lemmas against 4,371 counted tokens in the six
texts). What holds it back:

1. **We can't yet say how many rejections are wrong.** Of 49 candidate
   attempts on Deutsche Bahn, 45 were rejected, 43 with `dict_sense` (30) or
   `meaning_span` (13) as the reason. The log shows some correct swaps among
   them, but no one has counted how many. The reason is also only the
   *first* gate that failed: `check()` stops at the first failure, so fixing
   one gate may move an attempt to the next.
2. **Candidate supply.** About two thirds of unknown lemmas never produce a
   candidate (Deutsche Bahn: 41 have no thesaurus synonym, 20 none the reader
   knows, 3 none of the same POS). More supply pays only as far as the gates
   can tell a good candidate from a bad one.
3. **Gender.** A candidate noun of another gender is dropped. On
   Energiewende that was the commonest failure for 14 lemmas, more than
   `dict_sense` (13).
4. **A 0/1 reader model with hand-set constants.** The reader's vocabulary,
   cognates, word families and a fixed frequency floor decide `known()`;
   the floor and the learning-value weights are global constants.

Work packages, in the order to do them (numbers kept from the first draft):

| Order | WP | What | Expected payoff | Effort | Output-changing |
|---|---|---|---|---|---|
| 1 | 0 | Measure first: log every gate's verdict, read the current edits and a sample of rejections, bring the gold set up to date | tells us whether recall or precision is the problem | small | no |
| 2 | 1 | Gate fixes the measurement supports, starting with the English stemmer and inserted articles | recovers rejected good swaps | small–medium | yes (one switch per gate) |
| 3 | 10 | Change the article and adjective endings when the noun's gender changes | candidates already in the thesaurus; no new data | small probe, then medium | yes |
| 4 | 2 | New candidate sources: Odenet synonyms, then inverted WikDict | about half a point per text or less at today's conversion | medium | yes (source flags) |
| 5 | 8 | Selection order and pre-teaching list | pre-teaching 10 words adds 1–4 points (§13), the cheapest lever | small | yes |
| 6 | 6 | Reader probability model (needs a maintainer decision on the metric) | changes what the number means; size unknown | medium | yes |
| later | 3, 4, 5, 7 | Learned acceptance, distributional model, MT pivot, structural cuts | unmeasured; re-rank after WP0–WP2 | medium–large | yes |
| ongoing | 9 | Evaluation breadth and docs | enables the rest | ongoing | no |

---

## 2. Evidence

### 2.1 Latest run, statistics stage (maintainer reader)

| Text | Core before → after | Edits (delete / synonym / head) | Uncovered lemmas / tokens |
|---|---|---|---|
| fiction-kafka | 86.3% → 88.0% | 14 (11 / 3 / 0) | 90 / 96 |
| fiction-rumpelstilzchen | 97.1% → 97.1% | 0 | 23 / 25 |
| wiki-berliner_mauer | 84.6% → 86.3% | 12 (4 / 8 / 0) | 87 / 90 |
| wiki-deutsche_bahn | 81.3% → 81.6% | 4 (0 / 2 / 2) | 103 / 109 |
| wiki-energiewende_in_deutschland | 79.0% → 80.1% | 12 (5 / 5 / 2) | 132 / 155 |
| wiki-westliche_honigbiene | 84.3% → 85.3% | 8 (8 / 0 / 0) | — |
| **Total** | — | **50 (28 / 18 / 4)** | — |

`changed_share` is 0.0%–2.1% (Rumpelstilzchen 0.0%, Berliner Mauer 2.1%)
against a 15% cap, so the edit loop is not running out of budget; it is
running out of accepted candidates.

The run file also reports `glosses_needed_gloss_only` and
`glosses_needed_after`, but they are not comparable as a before/after pair:
Rumpelstilzchen goes 7 → 8 with zero edits, and Deutsche Bahn 94 → 96 with
four. They differ by definition, not by the edits:
`glosses_needed_gloss_only` is computed before edits with no exclusion,
while `glosses_needed_after` excludes the protected learning-budget words
(`run()` passes `exclude=kept`), so a zero-edit text and a 4-edit text both
move by construction. A matched pair (same exclusion before and after) is
what would measure the edits' effect on glosses (WP9); until then this plan
does not use them as evidence.

### 2.2 Funnel (attempt logs of the same run)

Deutsche Bahn, maintainer: 49 attempts, 4 accepted.

- Attempt reasons: `dict_sense` 30, `meaning_span` 13, `meaning` 1,
  `ngram` 1, accepted 4.
- Lemma outcomes: `no_synonyms` 41, `no_known_synonym` 20,
  `no_synonym_same_pos` 3, `gender` 5, `aux_sein` 3, `pos` 2,
  `dict_sense` 14, `meaning_span` 2, `ngram` 1, `quoted` 2,
  `partial` 2, `synonym` 2. The accepted edits are synonym 2 and head 2
  (`_substitute` reports a fully accepted head as `synonym` and a partly
  accepted lemma as `partial`). The outcome counts listed here add to 97,
  not 98, and the attempted lemmas to 21, not 22: re-derive both from the
  log (WP0).
- Conversion: 98 lemma outcomes; 64 had no usable candidate
  (`no_synonyms`, `no_known_synonym`, `no_synonym_same_pos`), 2 were
  quoted and never tried, 2 had no editable POS family, and 8 had a
  candidate that failed inflection (`gender` 5, `aux_sein` 3). 22 lemmas
  produced attempts, of which 4 were accepted (18%; 4 of the 30 lemmas
  that had a candidate, 13%). The gates, not supply, are the binding
  constraint for lemmas that already have a candidate: 18 of the 22
  attempted lemmas were rejected by them.
- Each attempt records only the first gate that failed, in this order:
  sentence meaning, cognate confirmation, dictionary sense, changed span,
  n-gram, collocation, grammar. The n-gram check was therefore reached by
  only 5 of the 49 attempts (and rejected 1 of them). The span cosine and
  n-gram delta are still logged for rejected swaps, so how many of the 30
  `dict_sense` rejections would also fail those two can be counted from the
  existing log.

Energiewende, maintainer: 65 attempts, 12 accepted. About 27–30% of the
attempted lemmas had an accepted swap (7 of 23–26), against 18% on Deutsche
Bahn, so "13–18%" elsewhere in this plan is the weaker of the two texts.

- Attempt reasons: `dict_sense` 37, `meaning_span` 11, `meaning` 4,
  `ngram` 1, accepted 12.
- Lemma outcomes: `no_synonyms` 40, `no_known_synonym` 36,
  `no_synonym_same_pos` 7, `gender` 14, `pos` 4, `dict_sense` 13,
  `meaning_span` 3, `deleted` 3, `synonym` 4, `partial` 3.

### 2.3 Concrete gate failures from the same run

Rejected by `dict_sense` (literal gloss-word overlap):

- `grenzüberschreitend → international`: the sentence translation was
  identical before and after (`span_cos 1.0`), n-gram delta `+3.287`.
- `zusammenlegen → verbinden` (merged → connected, span cos 0.489).
- `zusammenführen → kombinieren` (merged → combined, 0.64).
- `maßgeblich → bedeutend` (0.651); `ferner → auch` with identical English.

Rejected by `meaning_span` (chunk diff of the English):

- `ferner → weiter / zudem / zusätzlich`: chrF 96.1, sentence cos 0.985,
  rejected because the diff is `'' → "also"` (span cos 0.0).
- `Fahrgast → Passagier`: rejected because the diff is `'' → "the"`
  (span cos 0.0).
- `bestehend → gegeben` (existing → given, 0.456).

Accepted but wrong on reading (gold sw-16):

- `steigern → verbessern` (increase → improve; the translator renders both
  as "improved").

Also relevant: the gold set's statistics-stage subset is 31 pairs
(16 good, 14 wrong, 1 borderline): synonym 10 good / 4 wrong, cognate
3 good / 5 wrong / 1 borderline, delete 2 good / 4 wrong, head 1 good /
1 wrong. **Most of the wrong ones can no longer happen with today's
defaults**, judging from the code and `design.md` (not re-run):

- all 4 wrong deletions dropped *fortan*, *langfristig*, *vorher* or
  *insofern*, which `keep_meaning_adverbs` now protects (§25);
- all 5 wrong cognate swaps (and the borderline one) replaced a verb,
  adjective or adverb, and `cognate_swaps="nouns"` now excludes those (the
  3 good ones are nouns);
- `sw-00` lost *fünfjährigen* to a deletion that `QUANTITY_SUFFIXES` now
  blocks, and *stoppen* is now counted as known (`sw-04`).

That leaves `sw-08`, `sw-16` and `sw-19` as wrong swaps that may still occur.
So the gold set can't currently say how precise the stage is, for deletions
or anything else. The labels are Claude-labelled, not reviewed by the
maintainer. The sentence gates on the whole set last recorded 23/42 wrong
pairs caught and 56/60 good pairs passed (run `64edb08`); the two later run
files have no gold results.

### 2.4 Supply probe (read-only, six lab texts, maintainer reader)

Method: default `resources.load()` and `readers.load(res, None)`; default
`pipeline.Params()`; `analyse()` then `Doc`; unknown = counted and not
known (no edits). Candidates: `res.synonyms()` for OpenThesaurus;
`res.dictionary` (WikDict de→en) inverted over English gloss stems
(`en_stem` of `[a-z]+` words); kept only if the reader knows the candidate
and it matches the lemma's POS family, capitalisation, and (for nouns)
gender. Odenet: same-synset members. Only aggregate counts were printed.

| Text | Unknown lemmas | With a known OT synonym | With a known inverted-WikDict candidate | *New* lemmas (no known OT synonym) | Potential points from the new lemmas (overstated, see below) |
|---|---|---|---|---|---|
| fiction-kafka | 104 | 53 | 51 | 16 | +2.1 |
| fiction-rumpelstilzchen | 23 | 10 | 11 | 3 | +0.4 |
| wiki-berliner_mauer | 99 | 39 | 59 | 21 | +3.3 |
| wiki-deutsche_bahn | 105 | 33 | 42 | 19 | +7.1 |
| wiki-energiewende_in_deutschland | 139 | 48 | 69 | 32 | +6.8 |
| wiki-westliche_honigbiene | 98 | 40 | 39 | 14 | +2.5 |
| **Total** | **568** | **223** | **271** | **108** | — |

**The points column is too high.** Deutsche Bahn's +7.1 can't be right: the
text has 593 counted tokens at 81.3%, so about 111 uncovered tokens over 105
unknown lemmas, and 19 lemmas can hold at most 25 of them (4.2 points). The
likely cause (inferred, the probe isn't committed) is that it counted every
occurrence, while `coverage()` already counts a repeated unknown noun as
covered after its first time (`gloss_once_nouns`). Re-run it with
`uncovered_counts()` before using any figure in the column. The lemma counts
are not affected.

Odenet same-synset members add 19 more unknown lemmas with a known relative
across the six texts (nouns only: that is all `_load_odenet` loads). The
inverted-WikDict candidates are noisy when the shared English gloss is
generic (`Verkehr` → `Ampel`, `Kommunikation`, `Kontakt`).

**The dictionary gate won't filter them.** `dict_sense` passes a candidate
that shares a gloss stem with the original's sense, and these candidates are
*found* by a shared gloss stem. It can reject one only when the sentence's
translation picks out a different gloss. That source needs an independent
sense check (two shared glosses, corroboration from Odenet or
OpenThesaurus, or a context model) before it is switched on.

At 13–18% conversion, 108 new lemmas become roughly 15–20 accepted lemmas
across the six texts, and likely fewer, since that conversion was measured
on curated thesaurus candidates.

Resource sizes on disk: OpenThesaurus 48,648 synsets / 163,350 words;
WikDict 147,113 German headwords; Odenet deWordNet; Leipzig raw 744 MB
(5 × 1M sentences); n-gram model 68M tokens, 1.29M vocab, 3.97M bigrams,
5.59M trigrams; `bigrams-de.sqlite` (33 MB).

### 2.5 What is already good and must not regress

Deterministic counting, the gate funnel, the attempt log (which already
records `chrf`, `cos`, `span_cos`, `dict_sim`, `dict_pair`, `ngram_delta`,
`grammar_new`, `reason`), the learning-value budget, the adverb guard,
cognates confirmed in context, the trade-off ledger, the reading verdicts.
The problems above are inside that architecture, not a reason to replace it.

---

## 3. Constraints for every work package

From `CLAUDE.md` and `docs/DECISIONS.md`:

- **Code owns the loop.** Coverage is counted by `pipeline.Doc`; models
  propose, gates decide. A new path reports its funnel counts.
- **Deterministic and batch-invariant.** Same input, same output; check a
  new model or speed-up alone, batched and reversed before benchmarking.
- **Measured, then read.** Output-changing changes run `make benchmark
  --note …`, commit the run file and `docs/metrics.md`, add reading verdicts
  to `benchmarks/readings.json`, and someone reads every changed sentence.
  Coverage alone is not a result.
- **Output-changing shortcuts are switchable.** Every new gate, source,
  default or metric rule has a flag restoring the exact earlier behaviour,
  a row in `docs/tradeoffs.md`, and a dated section in `docs/design.md`.
  A changed default updates the README parameter table.
- **Benchmark twice** (old vs new) where a switch exists, and never while
  another model uses the CPU/GPU.
- **Library / scripts / deps.** The library never imports `scripts/`;
  CI installs the light core only (keep heavy imports inside functions; no
  new dependency without a reason in the PR).
- **Privacy.** No vocabulary exports, `data/`, or personal data in tracked
  files (`tests/test_hygiene.py`). Scripts may print counts and uncovered
  words, never a reader's known words. Any reader model fitted from an
  export stays local/runtime; its weights are not committed.
- **New data sources** are fetched by `scripts/setup_data.sh`, not
  committed, and add a row to the README licence table.

---

## 4. Work packages

### WP0. Measure before changing anything

**Goal.** Know whether the stage mostly loses good swaps or mostly accepts
bad ones, under today's defaults.

**Sketch.**

1. Log every gate's verdict for every attempt (dictionary, collocation and
   grammar too), not only the first failure. Decisions stay as they are.
2. Read all 50 current statistics edits (maintainer run) and label them.
3. Read a sample of rejected attempts, stratified by first-failing gate.
4. In the gold set, add the lemma and the replacement to each `sw-` pair
   (the statistics gates need both; a before/after pair alone can't be
   replayed), and mark which pairs today's defaults can still produce.
5. Commit the supply probe (§8) as a counts-only script, counting with
   `uncovered_counts()` and reporting each text's top-3 concentration.

**Acceptance.** Precision of current edits per kind; share of rejections
that were good swaps, per gate; no output change (identical edit logs).

---

### WP1. Swap- and delete-gate repairs and gold evaluation

**Goal.** Stop the existing gates rejecting unambiguous good swaps, and make
the swap-level and delete-level gates measurable against the gold set,
including their false rejections.

**Why.** 45 of 49 attempts were rejected on Deutsche Bahn, and §2.3 has
examples of correct swaps rejected for formal reasons. `scripts/gold_eval.py`
runs the sentence gates, including the n-gram fit and LanguageTool, but not
the statistics-stage checks (`Checker.meaning`, `span_near`, `_dict_reason`,
`_collocation_fails`). Gold holds only changes the stage accepted, so it
can't measure false rejections by itself; WP0's labels can.

One concrete bug to fix first: `resources.en_stem` leaves a final *e* on a
base form but cuts it from the inflected one (*merge* / *merg(ed)*,
*increase* / *increas(ed)*), and keeps doubled consonants (*stop* /
*stopp(ed)*). `span_near` uses it to find the changed chunk that holds the
edited word; when it misses and the translator changed more than one thing,
the worst chunk decides, which is how an unrelated inserted "also" can
reject a swap. The dictionary check's choice of sense uses it too. Strip the
final *e* and doubled consonant on both sides (as `cognates.skeleton` does),
behind a switch, with unit tests.

**Sketch.**

1. Extend the gold evaluation (a sibling script or a `--stage statistics`
   mode) to run the swap and delete gates on gold pairs whose `stage` starts
   with `statistics:`. Report caught-wrong and rejected-good per gate and per
   edit kind (synonym, cognate, head, delete), as `gold_eval.py` does. This
   is the baseline for everything below, together with WP0's labelled
   edits and rejected attempts.
2. `span_near` / `changed_spans` (`checks.py`): don't score an inserted or
   removed article as 0.0, nor an "also" that matches the German adverb
   being swapped. Keep prepositions, auxiliaries, conjunctions and negation
   in the diff: they carry relation and mood, which are already open gate
   gaps (`tradeoffs.md` §6). Treat an identical translation as weak
   evidence only (§9: the translator repairs wrong words). Add unit tests
   for the `Fahrgast → Passagier` and `ferner → …` shapes.
3. `_dict_reason` (`pipeline.py`): replace literal gloss-word overlap with
   a context-conditioned sense score. Candidate signals: sentence translation
   unchanged; dictionary gloss overlap (stems) as before; gloss embedding
   similarity (`dict_match="embedding"` was already tried and turned off:
   +0.0–0.4 points, 4 of 11 new swaps wrong, good and bad scores overlapping,
   §12, so it needs a second signal); distributional context similarity
   (WP4) if available. "Identical MT" is
   a positive signal, not `no_evidence`, but should be corroborated by one
   of the others because the translator repairs wrong words.
4. `ngram.compare` (`ngram.py`) already uses both sides: it scores the
   changed words after their left context, then the two words that follow.
   What is left to try is using the score to rank candidates and
   recalibrating the `-1.0` threshold on WP0's labels.
5. `_collocation_fails` (`pipeline.py`): replace "original pair attested ≥ 2
   and new pair count 0" with a smoothed association score (log-likelihood
   ratio or PMI with counts from `bigrams-de.sqlite` and the n-gram model),
   thresholded per frequency.
6. Cognate swaps: no work needed for now. The wrong gold examples are all
   outside `cognate_swaps="nouns"` (§2.3), so an English frequency list for
   register is not worth a new data source yet.
7. Deletions: they are 28 of the 50 edits, and no current precision figure
   exists (§2.3). Use WP0's reading of them; tighten the gate or report gains
   per edit kind if it is below swap precision.

**Switches.** Each gate change gets its own `Params` flag restoring the
old check (as `dict_match`, `ngram_check`, `collocation_check` already do).

**Acceptance.**

- WP0's labelled edits and rejections, plus gold: caught-wrong and
  rejected-good before and after, per gate and per edit kind. Gold alone is
  not enough to show "no new wrong swaps" (only about 3 of its wrong swaps
  can still occur), so every changed sentence is read.
- The §2.3 examples are in the gold set and correct in repro cases.
- Benchmark results report accepted edits and coverage gain per edit kind.
- One switch per change, each benchmarked both ways and read; reading
  verdicts recorded; `design.md` section and `tradeoffs.md` rows.
- Unit tests for span/dict edge cases alongside `tests/test_gates.py`.

**Open questions.** Is "identical MT" safe enough to use as a positive
without a second signal? Should the sense score be hand-weighted
(`[invented]`) first and learned in WP3? Who owns the gold labels (they are
currently Claude-labelled, not reviewed by the maintainer)?

---

### WP10. Article and adjective agreement when gender changes

**Goal.** Keep a candidate noun whose gender differs, by changing its
article and attributive adjectives with the morphology table.

**Why.** `inflect()` returns `gender` and drops the candidate. It was the
commonest failure for 14 lemmas on Energiewende and 5 on Deutsche Bahn (§9
put it at 7% of unknown lemmas). The change is grammatical and can be
checked deterministically (`agreement.py`, LanguageTool).

**Sketch.** First count how many of those lemmas would pass the meaning
gates once rewritten. If enough: rewrite determiner and adjectives in the
noun phrase, behind a switch. Reject when a pronoun or relative clause later
in the text refers back to the noun, since its gender would be left wrong.

---

### WP2. Candidate supply from resources already on disk

**Goal.** Increase the number of unknown lemmas that have a candidate the
reader knows, without adding a model.

**Why.** Two thirds of unknown lemmas never produce a candidate (§2.2);
§2.4 finds 108 extra lemmas in the inverted WikDict dictionary, about 15–20
accepted at today's conversion. Its value depends on WP1 (and later WP3),
and the dictionary gate does not filter this source (§2.4). Do Odenet (item
2) first, since that gate is independent of it.

**Sketch (each source behind a flag, default off until measured).**

1. **Bilingual thesaurus from WikDict.** Invert `Resources.dictionary`
   (German → English) to English stem → German headwords. Shared English
   gloss is a candidate relation. Filter: POS family, capitalisation, noun
   gender, attested/inflectable via `by_lemma_tag`, frequency band, and
   OpenThesaurus `BAD_TAGS` where the candidate appears in the thesaurus.
   Reuse the existing `candidates()` sorting, `max_candidates` and the whole
   gate funnel. Do not add an English synonym resource in v1; if added
   later (e.g. an English WordNet hop), it gets a licence row.
2. **Odenet same-synset members.** `Resources.wn_synsets` is loaded; only
   hypernyms are used today. Same-synset members are the synonym relation
   without the hypernym detail loss that made hypernyms off by default.
3. **Compound recombination (deprioritised).** A compound with another
   modifier or head usually names a different thing; broader nouns were 6 of
   7 wrong (§13), and §15 had to block several compound cuts. Try only with
   WP0's labels in hand.
4. **Morphological relatives.** If a word has no candidate, search the
   synonyms of its word-family base/derivative via `family_base`,
   `participle_index` and the nominalisation patterns, then inflect through
   the morph table. (For example, `erneuerbar` is 14 uncovered tokens on
   Energiewende and has no thesaurus entry.) Keep this conservative: only
   productive patterns, only forms the morph table attests.
5. (Later, WP4.) A distributional thesaurus from the Leipzig corpora
   (nearest reader-known, same-POS words; fastText for compounds) is the
   general version of this.

**Sketch of integration.** Add candidates to `candidates(d, t)` with their
own kind/score, keep the existing gate order and `candidate_policy`
behaviour, and record the source in `Attempt`/outcomes for funnel reporting
so per-source precision is visible.

**Acceptance.**

- For each source: six texts × readers, accepted edits, coverage, and every
  changed sentence read; wrong-swap rate must not rise against the current
  default; best source flagged on only after `make benchmark`, readings and
  trade-offs rows.
- Funnel report shows accepted/rejected per source and gate.
- Spelling/normalisation edge cases tested (umlauts, ß, compounds, gender).

**Risks.** Shared glosses are ambiguous (`Verkehr → Ampel`); noisy supply is
useless until WP1/WP3 make the gates discriminate. Candidates must inflect
(gender, verb forms, separable prefixes). Some sources may need an article
rewrite on gender change (WP10, measured on its own).

---

### WP3. Calibrated swap acceptance

**Goal.** Replace the pile of hand thresholds with one small calibrated
score over the features already logged, trained on gold + read edits and
validated on held-out texts.

**Why.** The constants were calibrated on 11 pairs / 49 swaps / one article;
thresholds are now the main source of both false accepts (`verbessern`) and
false rejects (`international`). The attempt logs already contain the
features (`chrf`, `cos`, `span_cos`, `dict_sim`, `dict_pair`,
`ngram_delta`, `grammar_new`, `reason`), and the gold set has labels; nothing
joins them today.

**Sketch.**

- Features: existing `Attempt` fields; dictionary overlap and embedding;
  context-LM and distributional scores (WP1, WP4); POS/morphology; candidate
  and original frequency; register tags; sentence length; change kind.
- Model: a small linear/logistic model (numpy; weights + training script +
  data provenance committed; no heavy dependency in the core). A switch
  `swap_gate=legacy|model` preserving the old path, plus the individual gate
  switches.
- Train/validate: never on the evaluation texts. Report calibration and
  precision/recall at the operating point on gold; then six texts and reading.
- Persist a joined feature/label table only under `data/` (never committed);
  scripts print counts and uncovered words, never known words.

**Acceptance.** On held-out texts, equal or better precision at higher
recall than the current gates; gold report; reading verdicts; design section;
trade-offs rows. If the model cannot beat the hand thresholds on the
available labels, stop and keep the improved hand gates.

**Prerequisite: labels.** Today there are 31 statistics gold pairs and one
entry in `benchmarks/readings.json`. A logistic model over ~15 features
cannot be trained and validated on held-out texts with that. WP3 starts only
once WP0's labelled rejected attempts plus WP9's labelling give a few hundred
labelled attempts, with whole texts held out. Until then, improve the hand
gates (WP1).

**Open questions.** How many labels is enough (aim: a few hundred, split by
text)? Who labels (maintainer review is needed)? A model output is a probability: should
edits be accepted above a threshold or ranked until the target?

---

### WP4. Use the corpus statistics much harder

**Goal.** Add a distributional component and make the LM useful as a
generator.

**Why.** The n-gram model is 68M tokens / 3.97M bigrams / 5.59M trigrams
(Leipzig 5 × 1M sentences, raw 744 MB on disk); used today only as a binary
filter at `-1.0` (1 rejection among the 5 Deutsche Bahn attempts that reached
it).
The only word-similarity signal is spaCy static vectors times `w_vec=2.0`.

**Sketch.**

1. Train a deterministic distributional model on the Leipzig data
   (word2vec/fastText or PPMI + SVD; decide against size and inference
   speed). word2vec in gensim is only reproducible with `workers=1` and a
   fixed `PYTHONHASHSEED` (gensim's `Word2Vec` documentation), and gensim
   would be a new dependency. Uses: (a) candidate generation restricted to reader-known,
   same-POS neighbours; (b) context ranking (similarity to the sentence
   window) replacing `_vector_sim`'s uncalibrated role; (c) sense
   discrimination for WP1's dictionary check.
2. LM: fill-in candidate generation from the
   tables within frequency bands the reader knows; optionally a larger
   corpus or 5-grams (new data via setup_data.sh + licence row; keep size
   and determinism in mind for eventual on-device use).
3. Evaluate each use on the gold set (separation measured as AUC or
   precision/recall) before plugging into the swap path; keep switches.

**Acceptance.** Measured gain on gold and on the six texts, read; no
non-determinism (float32/CPU), check batched/reversed; size/timing recorded.

---

### WP5. Word-level MT pivot candidate source

**Goal.** A context-sensitive candidate source from the existing opus-mt
pair, without sentence rewriting.

**Why.** The round trip (§22) is the best local generator and got 84.4% with
20/23 good, but produces whole-sentence paraphrases that need NLI and
anchoring. Restricting the pivot to the unknown token/span removes that
risk: the swap runs through the ordinary word gates.

**Sketch.** For an unknown token in its sentence: translate the sentence to
English (cached), then translate back with the German words before the token
forced as `target_prefix` and ask for alternatives at the next position
(CTranslate2 `translate_batch` with `return_alternatives`). opus-mt is a
sequence-to-sequence model, so it can't fill a masked span. Keep German
single words of the right POS/family, inflect through the morph table, send
through the gates. Use only CTranslate2 float32
(batch-invariant, §23). Cache translations as `cognates.py` does.

**Acceptance.** Per-source precision on gold and the six texts; reading;
deterministic; switch.

---

### WP6. Reader probability model (the measuring side)

**Goal.** Replace the 0/1 `known()` and the global constants with
P(known | reader, word), fitted from the reader's own vocabulary; report
expected coverage; make thresholds ability-scaled.

**Why.** The current model is yes/no: a word is known if the reader's
vocabulary has it, or it is a confirmed cognate, a word-family form, or at or
above `known_zipf_floor=5.0` (the same floor for every reader). The design
already notes the maintainer knows 96% of saved Zipf ≥ 5.5 words. Hand
constants (`term_max_zipf=3.0`, `protect_min_value=4.0`, the invented
learning-value weights) are cliffs. Meanwhile 10 unknown transparent
compounds on DB and 8 on EW (known head or modifier) are never counted
known, and `_FAMILY_SUFFIXES` is a fixed list.

**Sketch.**

- Features: Zipf news and general, POS, morphology, family base known,
  cognate, compound head/modifier known,
  derivational suffix, register, reading history (in-progress etc.).
- Fit on the reader's vocabulary (thousands of labels); validate by
  held-out AUC/calibration. Fit at runtime per reader; never commit weights
  trained on a private list.
- Selection bias: an export only records words the reader has met, so
  held-out AUC on the export overstates accuracy on words never seen. A
  counting change of this size also needs a check outside the export (for
  example, the maintainer marking unseen words from a fresh text before
  reading it) before it is trusted.
- Use P(known) for expected coverage, for the stop rule, for expected-gain
  edit targeting, and to replace the constants with ability-scaled values
  (keep old counting as a switch and keep reporting core + full coverage
  alongside expected coverage).
- Transparent compounds as a fitted probability (known parts → P(known
  compound)), validated separately against the export; not a blanket rule
  (Laufer's deceptive transparency).
- Derivation beyond `_FAMILY_SUFFIXES`: productive patterns (`-ung`,
  `-lich`, `-bar`, `ge-…-e`, nominalised infinitives/participles) with a
  learned probability and morph-table attestation.

**Acceptance.** Calibration/AUC on held-out vocabulary; the six texts and
readers report old core coverage, expected coverage and edits; no new wrong
swaps; switches and trade-offs rows. Openly labelled as a *counting* change
next to full coverage, as the §14 rules are.

**Open questions.** Is expected coverage acceptable as the headline metric,
or does core coverage stay the headline? (Recommend reporting both until the
maintainer decides.) How should a reader with no export (simulated or cold
start) fall back? The simulated-reader ability model is invented; a fitted
model would need a prior for cold start.

---

### WP7. Structural statistics: denominator and multi-token reductions

**Goal.** Cut or compress low-information spans and mine multi-token
simplifications with corpus statistics, not only single-token swaps.

**Why.** §26: sentence-level trimming needs 47–91% of the words to reach 98%
and a 15% cap buys +0.9–2.5 points. Unknown words cluster in clauses
(relative clauses, appositions, trailing modifiers, examples, list entries;
`drop_parentheticals` runs only inside `compress()`, which is off by
default), so span-level cuts should buy more
coverage per unit of retained importance. And German nominalisations /
Funktionsverbgefüge (`zur Verfügung stellen`, `in Betrieb nehmen`,
`durchgeführt werden`) are multi-token units whose parts are often unknown
together; no single-token swap covers them.

A capped sentence trim is already built (`trim_to_target`, off by default).
It was limited to verbless, list-like sentences because unrestricted trimming
cut plot and key facts (comment on `Params.trim_only_lists`, §31), so
clause-level cuts carry the same risk.

**Sketch.**

1. **Clause/span trimming.** Score spans with corpus importance (TextRank ×
   position, as `compress.py` does) plus unknown density; drop only what is
   needed to reach the target under word and importance caps; keep the
   reference guard, numbers, roles; stories off; mark cuts in the output.
   Compare against §26's sentence-level trim on the same texts.
2. **Mined multi-token patterns.** Candidate patterns from light-verb
   constructions / nominalisations discovered with PMI from the bigram and
   n-gram tables; instantiate with the morph table; pass every change
   through the existing fact/role/number/hedge/mood/adverb checks. Off by
   default; measure on six texts and read every change.

**Acceptance.** Coverage and importance-retained numbers under the same caps,
before/after; read; switches; design section; trade-offs rows.

---

### WP8. Selection objective and pre-teaching

**Goal.** Make the edit order and the pre-teach list follow expected
utility.

**Why.** Coverage is token-weighted; the current `edit_order="value"` sorts
by learning value with counts only as a tiebreak, so a 1-token lemma can
outrank a 14-token one (e.g. `erneuerbar` on Energiewende). The
changed-share cap never binds (0.0–2.1% vs 15%), so order only matters once
supply grows, but it will then. Pre-teaching the top 10 words already
gives 1–4 points (§13; e.g. DB 81.3% → 84.3%) and is the cheapest
product-side lever.

**Sketch.** Edit selection by expected utility = uncovered tokens ×
P(window of the sentence accepts) × P(reader knows candidate) / risk, with
learning value as the constraint on what must stay unknown. Pre-teach
list chosen by expected encounters across a pool of texts (frequency and
repeat weighted) rather than one text; keep the "learn before reading"
report. Text ordering/eligibility for a reader follows from the WP6 model.

**Acceptance.** Preteach numbers on six texts; edit order ablation with
readings; switches (`edit_order` already exists; extend rather than replace
silently).

---

### WP9. Evaluation breadth and process

**Goal.** Reduce overfitting and make statistical changes measurable.

**Sketch.**

- Add more held-out texts and readers; the six texts and one real vocabulary
  are what every threshold is tuned on. A held-out set is the precondition
  for trusting WP3/WP6.
- Add the statistics-stage gold evaluation (WP1) to the benchmark report.
- Explain or fix `glosses_needed_gloss_only` vs `glosses_needed_after`
  (they move with zero edits, §2.1) so the two can be read as a pair.
- Have the maintainer review/extend the gold labels; they are currently
  Claude-labelled.
- Bring the docs up to the code before adding sections: `design.md` ends at
  §27 although code comments cite §29–§32; `tradeoffs.md` lists sentence
  trimming and cognate swap targets as "not built" though both are in the
  code; `HANDOFF.md` (2026-12-13) lists finished work as next.
- Record a new run with gold results (the two latest have none).
- Join `attempts-*.jsonl` with gold verdicts into a local training table
  (never committed if it contains a reader's vocabulary).
- Keep the `docs/CHANGELOG.md`, `docs/design.md`, `docs/tradeoffs.md`,
  `docs/HANDOFF.md` updates per the repo rules.

---

## 5. Sequencing

Steps 1–3 are the committed next steps; the rest is a backlog to re-rank on
their numbers.

1. **WP0.** No output change. It decides what WP1 should fix, and whether
   the stage needs recall or precision first.
2. **WP1.** The stemmer fix first, then whatever WP0's labels support.
3. **WP10** probe: count the gender cases that would pass, then decide.
4. **WP2**, Odenet synonyms first; inverted WikDict only with an independent
   sense check.
5. **WP8** whenever convenient; it does not depend on the gates.
6. **WP6** needs a maintainer decision on the metric before it is built.
7. **WP3** once there are a few hundred labelled attempts; **WP4**, **WP5**
   and **WP7** only if the numbers above still leave a gap. **WP9** ongoing.

Each step is one PR with: switch, `make benchmark --note`, committed run and
`docs/metrics.md`, reading verdicts in `benchmarks/readings.json`, a dated
`design.md` section and `tradeoffs.md` rows.

---

## 6. Non-goals

- LLM proposals/rewrites and model hygiene (§17–27 paths) — separate.
- The NLI/facts/claims review path (`review.py`) — unchanged.
- New dependencies in the light core; heavy imports stay inside functions.
- Reaching 98% by removing the words worth learning (the 2% budget stays).
- Article/gender rewriting as part of WP2 (possible later, own measurement).

---

## 7. Open questions for the maintainer

0. Is the statistics stage where the next effort belongs? It adds about 1
   point per text today and its largest new source about half a point, while
   five of the six texts are 10–18 points short of 98% (latest run). The
   round trip added 2.4 points on Deutsche Bahn and 0.7 on Energiewende.
1. Priority: text-side (WP2/WP4) or metric-side (WP6) first? WP6 changes
   what the headline number means, so it needs a decision before it is built.
2. Is expected coverage an acceptable second headline next to core and full
   coverage, or should the 0/1 core number remain the only target?
3. Who reviews and extends the gold set (currently partly Claude-labelled)?
   WP3 needs more labelled pairs than the 31 statistics pairs available now.
4. New data sources for WP2/WP4: English WordNet (bilingual thesaurus hop), more Leipzig or
   Wikipedia for the LM — which are acceptable, each with a README licence
   row and `setup_data.sh` fetch?
5. Where should this plan live once work starts: keep `docs/plans/`, or fold
   it into `docs/design.md` / `docs/HANDOFF.md` then?

---

## 8. Appendix: reproducing the supply probe

Not yet saved as a script (it was a read-only check); WP0 step 5 commits
it, counting uncovered tokens with `uncovered_counts()` (§2.4). To reproduce: load
resources and the default reader; run `analyse` with default `Params`;
for each unknown counted token, collect its lemma; query OpenThesaurus via
`Resources.synonyms`; build the inverted dictionary from
`Resources.dictionary` by lowercasing each gloss, splitting `[a-z]+`, and
applying `en_stem`; keep candidates the reader knows that pass the lemma's
POS family (`pipeline._family` / `_has_family`), capitalisation for
nouns/others, and noun gender; count unknown lemmas with no known
OpenThesaurus synonym but at least one such candidate, and sum their
uncovered token counts over the text's counted tokens. Aggregate counts
only; never print a reader's known words. The numbers in §2.4 are from that
procedure on the six texts.
