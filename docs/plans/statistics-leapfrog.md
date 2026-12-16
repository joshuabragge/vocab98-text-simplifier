# Statistics stage: review and plan for a leapfrog

Status: proposal, no code. For review, design and implementation.

Date: 2026-12-15 (revised the same day after review: corrected counts,
gate conversion rate, deletions, labels; see the PR thread). Basis: repository at the initial public release
(`74605d4`), the latest recorded benchmark (`2026-12-14-015725-3a12882`),
the attempt logs of that run, the gold set (`benchmarks/gold/sentence-pairs.jsonl`),
and a read-only probe of the lexical resources already in `data/raw`.
All numbers below are counts from those sources or from that probe. The
probe's potential numbers are **upper bounds before any semantic precision
loss** and were not read edit by edit.

---

## 1. Summary

The statistics stage is well built and correctly measured, but it is not
limited by its loop, its ranking or its learning-value budget. Four things
cap it:

1. **Gate brittleness (binding today).** Of 49 candidate attempts on
   Deutsche Bahn, 45 were rejected, 43 of them by two gates: 30 by
   `dict_sense` and 13 by `meaning_span`. Of the 22 lemmas that produced
   an attempt, 4 were accepted (18%; 13% of the 30 lemmas that had a
   candidate). The attempt log shows
   both gates rejecting correct swaps for formal reasons (a literal gloss
   word missing; the English translator inserting or dropping an article or
   an "also"). The statistics-stage gates have never been scored against the
   gold set.
2. **Candidate supply.** Roughly two thirds of unknown lemmas never produce
   a candidate: 41 unknown lemmas on Deutsche Bahn have no thesaurus
   synonym at all, another 20 have none the reader knows and 3 none of the
   same POS. The stage makes 0–14 edits per text against ~100 unknown lemmas
   per text, so coverage moves by tenths of a point to under two points.
   More supply only pays once the gates convert it (item 1): at today's
   13–18% conversion, WP2's 108 new lemmas would yield roughly 15–20
   accepted lemmas across the six texts.
3. **Deletions carry most of the gain and are the least precise.** 28 of the
   50 maintainer-run statistics edits are deletions (Kafka 11 of 14,
   Honigbiene 8 of 8), and deletion is the worst gold category (2 good,
   4 wrong). The supply analysis below is about swaps; the deletion path
   needs its own gold measurement (WP1).
4. **A 0/1 reader model with hand-set constants.** `known()` is binary and
   the rules that soften it are global constants (`known_zipf_floor=5.0`,
   `term_max_zipf=3.0`, the invented learning-value weights) rather than a
   reader model. That leaves transparent compounds, more derivations and
   per-reader ability out of the numerator, and makes the "98%" target a
   cliff.

Ranked work packages:

| WP | What | Expected payoff | Effort | Output-changing |
|---|---|---|---|---|
| 1 | Swap- and delete-gate repairs + gold evaluation of those gates + labelling of rejected attempts | recovers rejected good swaps; measures the deletion path; makes all later numbers trustworthy | small–medium | yes (one switch per gate) |
| 2 | Candidate supply from resources on disk (inverted WikDict, Odenet synonyms, compound recombination, morph relatives) | largest text-side ceiling, but conditional on WP1: probe ceiling +0.4 to +7.1 points per text before any gate; at today's 13–18% conversion, roughly 15–20 accepted lemmas across six texts | medium | yes (new source flags) |
| 3 | Calibrated swap acceptance (feature join + learned reranker) | needed for WP2; replaces magic thresholds | medium | yes (new gate switch) |
| 4 | Distributional model + bidirectional LM + LM as generator | more candidates, better context fit and ranking | medium–large | yes |
| 5 | Word-level MT pivot as a candidate source | context-sensitive supply without an LLM | medium | yes |
| 6 | Reader probability model (fitted on the reader's vocabulary), transparent compounds, derivations | a more faithful measure of what the reader knows, and per-reader floors; could move the metric by double digits, which is why it needs validation beyond the export | medium | yes (counting switches) |
| 7 | Structural statistics: clause-level trimming and mined multi-token patterns | attacks the denominator and 2–4 token spans; complements §26 | medium–large | yes (off by default) |
| 8 | Selection objective and pre-teaching list | better use of what supply exists; cheap product lever | small | yes |
| 9 | Evaluation breadth (held-out texts, labels, more readers) | limits overfitting; enables all of the above | ongoing | no |

Committed next steps: WP1 (gold evaluation of the swap and delete gates,
labelled rejected attempts, the supply probe as a script, plus the two
known failure-mode fixes behind switches), then WP2's simplest source
(inverted WikDict + Odenet synonyms). WP3–WP9 are a ranked backlog, to be
re-ranked on WP1's numbers.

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
  accepted lemma as `partial`).
- Conversion: 98 lemma outcomes; 64 had no usable candidate
  (`no_synonyms`, `no_known_synonym`, `no_synonym_same_pos`), 2 were
  quoted and never tried, 2 had no editable POS family, and 8 had a
  candidate that failed inflection (`gender` 5, `aux_sein` 3). 22 lemmas
  produced attempts, of which 4 were accepted (18%; 4 of the 30 lemmas
  that had a candidate, 13%). The gates, not supply, are the binding
  constraint for lemmas that already have a candidate: 18 of the 22
  attempted lemmas were rejected by them.

Energiewende, maintainer: 65 attempts, 12 accepted.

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
1 wrong. Some wrong deletions were fixed later by the adverb guard; some
labels came from the pre-§29 defaults. The labels are marked as
Claude-labelled, not yet reviewed by the maintainer.

### 2.4 Supply probe (read-only, six lab texts, maintainer reader)

Method: default `resources.load()` and `readers.load(res, None)`; default
`pipeline.Params()`; `analyse()` then `Doc`; unknown = counted and not
known (no edits). Candidates: `res.synonyms()` for OpenThesaurus;
`res.dictionary` (WikDict de→en) inverted over English gloss stems
(`en_stem` of `[a-z]+` words); kept only if the reader knows the candidate
and it matches the lemma's POS family, capitalisation, and (for nouns)
gender. Odenet: same-synset members. Only aggregate counts were printed.

| Text | Unknown lemmas | With a known OT synonym | With a known inverted-WikDict candidate | *New* lemmas (no known OT synonym) | Potential points from the new lemmas (upper bound) |
|---|---|---|---|---|---|
| fiction-kafka | 104 | 53 | 51 | 16 | +2.1 |
| fiction-rumpelstilzchen | 23 | 10 | 11 | 3 | +0.4 |
| wiki-berliner_mauer | 99 | 39 | 59 | 21 | +3.3 |
| wiki-deutsche_bahn | 105 | 33 | 42 | 19 | +7.1 |
| wiki-energiewende_in_deutschland | 139 | 48 | 69 | 32 | +6.8 |
| wiki-westliche_honigbiene | 98 | 40 | 39 | 14 | +2.5 |
| **Total** | **568** | **223** | **271** | **108** | — |

Odenet same-synset members add 19 more unknown lemmas with a known relative
across the six texts. The candidates are noisy when the shared English gloss
is generic (`Verkehr` → `Ampel`, `Kommunikation`, `Kontakt`); the filters
remove some, and a context-sense model (WP1/WP3) is what makes the rest
usable. Treat these as ceilings, not predictions.

Two discounts apply before reading the last column as a payoff:

- **Gate conversion.** The ceiling assumes every new lemma is swapped. At
  the 13–18% conversion measured on Deutsche Bahn (§2.2), 108 lemmas
  become roughly 15–20 accepted lemmas across the six texts. WP2 is worth
  its ceiling only to the extent WP1/WP3 raise conversion without
  admitting wrong swaps.
- **Concentration.** Deutsche Bahn's +7.1 comes from 19 lemmas, so a few
  high-frequency lemmas (likely domain terms) must carry most of it. The
  probe script (WP1) should report the share of each text's ceiling carried
  by its top 3 lemmas, and whether their candidates are right on reading.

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

### WP1. Swap- and delete-gate repairs and gold evaluation

**Goal.** Stop the existing gates rejecting unambiguous good swaps, and make
the swap-level and delete-level gates measurable against the gold set,
including their false rejections.

**Why.** 45 of 49 attempts rejected on Deutsche Bahn, 30 by `dict_sense`
and 13 by `meaning_span`; §2.3 has five examples of correct swaps rejected
for formal reasons. `scripts/gold_eval.py` currently runs only the
round-trip/model gates (facts/roles/hedges/mood, meaning adverbs, anchoring,
German sanity, agreement, n-gram fit, LanguageTool, meaning both ways); the
statistics-stage checks (`Checker.meaning`, `span_near`, `_dict_reason`,
`ngram.compare`, `_collocation_fails`, `new_grammar_errors`) are not
evaluated there, even though 31 gold pairs come from the statistics stage.
Deletions are 28 of the 50 statistics edits in the latest maintainer run and
the least precise gold category (2 good / 4 wrong), so they need the same
measurement. And the gold set holds only stage *outputs*: a gate that
wrongly rejects a good swap never produces a gold pair, so gold alone cannot
measure false rejections.

**Sketch.**

1. Extend the gold evaluation (a sibling script or a `--stage statistics`
   mode) to run the swap and delete gates on gold pairs whose `stage` starts
   with `statistics:`. Report caught-wrong and rejected-good per gate and per
   edit kind (synonym, cognate, head, delete), as `gold_eval.py` does. This
   is the baseline for everything below. Alongside it:
   - **Labels for rejected attempts.** Add the §2.3 rejected-but-correct
     cases to the gold set, and have the maintainer label a sample of
     rejected attempts from the `attempts-*.jsonl` logs (stratified by
     gate). Without these, rejected-good is unmeasurable and WP3 has too few
     labels.
   - **Commit the supply probe** (§8) as a script that prints aggregate
     counts only, including the per-text top-3 concentration (§2.4), so the
     WP2 ceiling is reproducible and re-run after each gate change.
2. `span_near` / `changed_spans` (`checks.py`): ignore English function
   words (articles, auxiliaries, prepositions, conjunctions, "also") before
   diffing; do not score an inserted or removed function word as 0.0; treat
   a normalised-identical translation as positive evidence. Add unit tests
   for the `Fahrgast → Passagier` and `ferner → …` shapes.
3. `_dict_reason` (`pipeline.py`): replace literal gloss-word overlap with
   a context-conditioned sense score. Candidate signals: sentence translation
   unchanged; dictionary gloss overlap (stems) as before; gloss embedding
   similarity (existing `dict_match="embedding"` machinery) calibrated;
   distributional context similarity (WP4) if available. "Identical MT" is
   a positive signal, not `no_evidence`, but should be corroborated by one
   of the others because the translator repairs wrong words.
4. `ngram.compare` (`ngram.py`): score the changed word with both left and
   right context, and score the full changed span rather than a mean over
   three positions; use the score to rank candidates and to gate at a
   calibrated threshold instead of the lax `-1.0` mean window. Keep the old
   bar behind the switch while calibrating.
5. `_collocation_fails` (`pipeline.py`): replace "original pair attested ≥ 2
   and new pair count 0" with a smoothed association score (log-likelihood
   ratio or PMI with counts from `bigrams-de.sqlite` and the n-gram model),
   thresholded per frequency.
6. Cognate swaps: the gold subset is 3 good / 5 wrong / 1 borderline, all
   register or sense (`absurd`, `vertikal`, `inspiziert`, `exklusiv`,
   `gespalten`, `transformiert`). Add the English word's frequency/register
   to the cognate decision (a rare or formal English cognate is not "known"
   to an English B1 reader). This needs an English frequency list — a new
   data source (setup_data.sh + README licence row). Keep
   `cognate_swaps="nouns"` unless measured otherwise.
7. Deletions: report the delete gate's gold result separately and read
   every deletion in the six-text benchmark. If deletion precision stays
   below swap precision, the coverage gains in §2.1 overstate the stage, and
   deletions should be tightened (or the benchmark should report gains per
   edit kind) before WP2 adds supply.

**Switches.** Each gate change gets its own `Params` flag restoring the
old check (as `dict_match`, `ngram_check`, `collocation_check` already do).

**Acceptance.**

- Gold statistics pairs: the caught-wrong / rejected-good table is reported
  before and after, per gate and per edit kind (including delete); the §2.3
  examples are in the gold set and correct in repro cases; no new wrong
  swaps on gold.
- A labelled sample of rejected attempts exists (maintainer-reviewed), and
  the supply probe is a committed script.
- Benchmark results report accepted edits and coverage gain per edit kind.
- One switch per change, each benchmarked both ways and read; reading
  verdicts recorded; `design.md` section and `tradeoffs.md` rows.
- Unit tests for span/dict edge cases alongside `tests/test_gates.py`.

**Open questions.** Is "identical MT" safe enough to use as a positive
without a second signal? Should the sense score be hand-weighted
(`[invented]`) first and learned in WP3? Who owns the gold labels (they are
currently Claude-labelled, not reviewed by the maintainer)?

---

### WP2. Candidate supply from resources already on disk

**Goal.** Increase the number of unknown lemmas that have a candidate the
reader knows, without adding a model.

**Why.** Two thirds of unknown lemmas never produce a candidate (§2.2);
§2.4 quantifies the untapped supply: 108 extra lemmas from the inverted
WikDict dictionary alone, a ceiling of +0.4 to +7.1 points per text before
any gate. At today's 13–18% conversion that is about 15–20 accepted lemmas
across six texts, so WP2 follows WP1: its value scales with how much WP1
(and later WP3) raise conversion at the same precision.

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
3. **Compound recombination.** For an unknown compound, look for a known
   compound with the same head and a known modifier (or same modifier and a
   known head), respecting the existing `CONTRASTS` and `compound_siblings`
   vetoes (the latter exists as a guard only). Guard with frequency and
   class of the modifier/head.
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
rewrite on gender change (not proposed here; `gender` rejections were 14 on
Energiewende and stay rejected unless a separate article-adjustment change is
measured).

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
once WP1's labelled rejected attempts plus WP9's labelling give a few hundred
labelled attempts, with whole texts held out. Until then, improve the hand
gates (WP1).

**Open questions.** How many labels is enough (aim: a few hundred, split by
text)? Who labels (maintainer review is needed)? A model output is a probability: should
edits be accepted above a threshold or ranked until the target?

---

### WP4. Use the corpus statistics much harder

**Goal.** Add a distributional component and make the LM bidirectional and
useful as a generator.

**Why.** The n-gram model is 68M tokens / 3.97M bigrams / 5.59M trigrams
(Leipzig 5 × 1M sentences, raw 744 MB on disk); used today only as a
forward-context binary filter at `-1.0` (1 rejection in 49 attempts on DB).
The only word-similarity signal is spaCy static vectors times `w_vec=2.0`.

**Sketch.**

1. Train a deterministic distributional model on the Leipzig data
   (word2vec/fastText or PPMI + SVD; decide against size and inference
   speed). Uses: (a) candidate generation restricted to reader-known,
   same-POS neighbours; (b) context ranking (similarity to the sentence
   window) replacing `_vector_sim`'s uncalibrated role; (c) sense
   discrimination for WP1's dictionary check.
2. LM: bidirectional / masked score; fill-in candidate generation from the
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
English (cached), take the aligned/masked English span, translate back with
n-best, keep German single words of the right POS/family, inflect through
the morph table, send through the gates. Use only CTranslate2 float32
(batch-invariant, §23). Cache translations as `cognates.py` does.

**Acceptance.** Per-source precision on gold and the six texts; reading;
deterministic; switch.

---

### WP6. Reader probability model (the measuring side)

**Goal.** Replace the 0/1 `known()` and the global constants with
P(known | reader, word), fitted from the reader's own vocabulary; report
expected coverage; make thresholds ability-scaled.

**Why.** The current model treats every word below `known_zipf_floor=5.0`
as unknown and every word above as known, regardless of reader; the design
already notes the maintainer knows 96% of saved Zipf ≥ 5.5 words. Hand
constants (`term_max_zipf=3.0`, `protect_min_value=4.0`, the invented
learning-value weights) are cliffs. Meanwhile 10 unknown transparent
compounds on DB and 8 on EW (known head or modifier) are never counted
known, and `_FAMILY_SUFFIXES` is a fixed list.

**Sketch.**

- Features: Zipf news and general, POS, morphology, family base known,
  cognate (+ English frequency, WP1), compound head/modifier known,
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
parentheses are already dropped), so span-level cuts should buy more
coverage per unit of retained importance. And German nominalisations /
Funktionsverbgefüge (`zur Verfügung stellen`, `in Betrieb nehmen`,
`durchgeführt werden`) are multi-token units whose parts are often unknown
together; no single-token swap covers them.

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
supply grows, but it will then. Pre-teaching top 5/10/20 words already gives
+1.4–2.5 points (e.g. DB 81.3% → 84.3% with 10 words) and is the cheapest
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
- Join `attempts-*.jsonl` with gold verdicts into a local training table
  (never committed if it contains a reader's vocabulary).
- Keep the `docs/CHANGELOG.md`, `docs/design.md`, `docs/tradeoffs.md`,
  `docs/HANDOFF.md` updates per the repo rules.

---

## 5. Sequencing

Steps 1–2 are the committed next steps; steps 3–6 are a ranked backlog to
re-rank once WP1's gold table exists.

1. **WP1** first: without trustworthy swap and delete gates, a larger
   candidate stream would only produce more wrong edits. Get the gold table
   for those gates (including labelled rejected attempts), commit the probe,
   and fix the two brittle checks behind switches.
2. **WP2** (inverted WikDict + Odenet synonyms first), measured with WP1's
   gates: the cheapest large supply jump, worth what WP1's conversion makes
   of it. Read every edit.
3. **WP3** once there are a few hundred labelled attempts (WP1 adds some;
   WP9 labels more): learned acceptance so the noisier sources from WP2/WP4 can
   be used at the same precision.
4. **WP4** (distributional model, bidirectional LM) alongside WP2 as the
   general supply and ranking upgrade; **WP6** in parallel if the metric
   itself is on the table (it changes the target, so it needs a maintainer
   decision early).
5. **WP5** only if supply is still short after WP2/WP4.
6. **WP7** as its own line (denominator), off by default; **WP8** small and
   anytime; **WP9** ongoing.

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

1. Priority: text-side (WP2/WP4) or metric-side (WP6) first? WP6 changes
   what the headline number means, so it needs a decision before it is built.
2. Is expected coverage an acceptable second headline next to core and full
   coverage, or should the 0/1 core number remain the only target?
3. Who reviews and extends the gold set (currently partly Claude-labelled)?
   WP3 needs more labelled pairs than the 31 statistics pairs available now.
4. New data sources for WP1/WP4: an English frequency list (cognate
   register), English WordNet (bilingual thesaurus hop), more Leipzig or
   Wikipedia for the LM — which are acceptable, each with a README licence
   row and `setup_data.sh` fetch?
5. Where should this plan live once work starts: keep `docs/plans/`, or fold
   it into `docs/design.md` / `docs/HANDOFF.md` then?

---

## 8. Appendix: reproducing the supply probe

Not yet saved as a script (it was a read-only check); WP1 step 1 commits
it. To reproduce: load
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
