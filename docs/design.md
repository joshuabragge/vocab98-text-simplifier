# Design and lab notebook: coverage-targeted rewriting, statistics first

This is the project's design and its running lab notebook. Sections are
dated and in the order the work happened; a later section supersedes an
earlier one where they disagree (the defaults in `src/vocab98/pipeline.py`'s
`Params` are the current truth). `§N` in code comments points here.

> **Module names since the public repository (2026-12-13).** Sections below
> name files as they were in the lab: the library now lives in
> `src/vocab98/` (`pivot_ct2.py` → `roundtrip.py`, `llm_propose.py` →
> `propose.py`, `ollama_llm.py` → `ollama.py`; the Apple clients moved from
> the scripts into `apple.py`, `Article` into `article.py`) and the
> experiments in `scripts/`.

Scope: an offline lab (Python, macOS) that rewrites a German article toward
a target lexical coverage for one reader, and measures how well it did. It
started inside the [Lichtung](https://lichtung.xyz) reading app's repository
as research for the app and the Web Reader for LingQ browser extension;
shipping it on-device is a later decision.

Background: the idea started as "simplify a sentence with an LLM, verify,
loop" and was turned around to statistics first, LLM last. Lichtung's
comprehension model (a probability that a reader doesn't know a word, from
LingQ level, word frequency and a fitted ability) plugs in later; see §6.

## 1. Goal

Authentic German that a B1 learner wants to read usually sits around 85–93%
coverage. Rewrite it so that the reader's coverage reaches a target
(default **98%**, Hu & Nation 2000; Schmitt et al. 2011) with as few edits
as possible, while keeping the meaning and the grammar.

**Order of preference:** do nothing, then delete, then swap a word for a
synonym, then gloss, and only then ask an LLM to rewrite. Statistical and
rule-based methods do the bulk; a local LLM handles what they can't. Plain
code, never the LLM, measures coverage and decides when to stop.

## 2. Decisions (maintainer, 2026-12-13)

| # | Decision |
|---|---|
| D1 | Measure top-down (article → paragraph → sentence), fix the worst first, stop when the **article** reaches the target |
| D2 | Synonym preference: known by the reader > learning (LingQ level 3–4) > much more frequent |
| D3 | Local LLM on the Mac (Apple Foundation Models or Ollama) for the context-fit check, agreement repair and last-resort rewrite. Code owns the loop and the coverage count |
| D4 | Meaning check by translating original and edit to English and comparing the English (chrF + embedding similarity). No back-translation |
| D5 | LanguageTool for German grammar, because English translation hides agreement errors |
| D6 | Claude reviews a sample of edits and the aggregate report, calibrated against a gold set the maintainer marks |
| D7 | Simulated readers from the ability model, plus messy variants and the maintainer's real LingQ export; mock LingQ server for end-to-end runs |
| D8 | Starts now with a 0/1 `known(word)`; the comprehension formula replaces it later without other changes |

Accepted from the review of the first sketch (same day):

| # | Change |
|---|---|
| R1 | Decide per **lemma**, not per occurrence: one replacement used everywhere in the article. Pick the lemma that raises article coverage most first (repeats first), then fall back to worst-sentence-first for rewrites |
| R2 | Treat multi-word units (idioms, separable verbs, fixed phrases) as one item from analysis onward |
| R3 | Re-check each sentence after all its edits, and check each paragraph's English similarity, to catch interacting edits and cumulative drift |
| R4 | The pipeline emits an **edit plan** (each edit, its rung, its scores); the text is rendered from it. Runs are reproducible: temperature 0, versions of prompts and data packs in every report |
| R5 | The lab runs baselines: no change, gloss only, one-shot LLM "simplify for this level", and this pipeline |
| R6 | Report sentence length and clause depth, but do not edit for syntax yet |
| R7 | Report text coverage and coverage-with-glosses separately; cap protected words at the learning budget |

## 3. Pipeline

```
 INPUTS: article (German) · reader vocabulary · target (98%)
                                 │
 ① ANALYSE                       ▼
   sentences → tokens → lemma / POS (spaCy de_core_news)
   multi-word units: separable verbs (dep label svp), idioms, fixed phrases
   exclude proper nouns, numbers, foreign words
                                 │
 ② SCORE (top-down)              ▼
   known(lemma or unit) → 0/1 (formula later)
   coverage: article → paragraph → sentence
   GATE: ≥ target → stop · < floor → "pick an easier text"
                                 │
 ③ PROTECT                       ▼
   keep up to the learning budget (100% − target) of unknowns on purpose:
   frequent and repeated lemmas; gloss them at first occurrences
                                 │
 ④ SUBSTITUTE (per lemma)        ▼     ◄──────────────────────────┐
   pick the unknown lemma that raises article coverage most        │
   a. delete if optional modifier (adj / adv / apposition)         │
   b. synonyms (OpenThesaurus + embeddings), rank:                 │
      known > learning > frequency, context fit                    │
   c. re-inflect each occurrence                                   │
                                 │                                 │
 ⑤ CHEAP CHECKS (no LLM)         ▼                                 │
   coverage up, no new unknowns, protected words kept              │
   names / numbers unchanged                                       │
   DE→EN of original and edit, compare (chrF + embedding)          │
   LanguageTool: no new errors                                     │
   then again per whole sentence, and EN similarity per paragraph  │
          pass │                              fail │               │
               │                                   ▼               │
 ⑥ LOCAL LLM   │   1. fit check   2. agreement repair (no new      │
               │   words)   3. sentence rewrite (words to replace   │
               │   / keep) → back through ⑤, retry ≤ N              │
               │   → still failing: gloss instead                   │
               ▼                                   ▼               │
 ⑦ RE-SCORE    article ≥ target → STOP · edit budget spent → STOP  │
               else next lemma, then worst sentence ───────────────┘
                                 │
 ⑧ OUTPUT                        ▼
   edit plan → rendered text, original per sentence, glosses
   text coverage and coverage with glosses, before → after
   edits by rung, LLM calls, similarity and grammar scores,
   sentence length and clause depth (report only)
```

## 4. Tunable parameters

| Layer | Parameter | Starting value |
|---|---|---|
| ① | Tokens excluded from the count (names, numbers, function words?) | names + numbers |
| ① | Lemma matching, separable-verb rejoin, idiom list | on, on, small list |
| ① | Compound splitting minimum part length (for finding synonyms only, never to count a word known) | 4 |
| ② | What counts as known | Known (+ level 4 as a variant) |
| ② | Article target / paragraph target / max unknowns per sentence | 98% / 96% / 1 |
| ② | Floor below which we refuse | 88% |
| ③ | Learning budget | 100% − target |
| ③ | Protect: minimum Zipf frequency, minimum repeats | tune / 3 |
| ③ | Gloss protected words at first N occurrences | 2 |
| ④ | Deletion on/off and which modifier types | on: adj, adv |
| ④ | Synonym sources, max candidates per lemma | OpenThesaurus + embeddings, 10 |
| ④ | Rank weights: known / learning / frequency / context fit | tune |
| ④ | Minimum Zipf gain for a "more common" synonym | 0.5 |
| ④ | Agreement-free swaps only vs allow gender/article change | agreement-free (v1) |
| ⑤ | EN similarity thresholds (chrF, cosine), per edit and per paragraph | calibrate on gold set |
| ⑤ | Grammar: zero new errors vs allowed categories | zero new |
| ⑥ | Steps enabled (fit / repair / rewrite), model, prompt version | all |
| ⑥ | Retries N, temperature | 2, 0 |
| ⑥ | Rewrite only if a sentence still has ≥ K unknowns | 2 |
| ⑥ | One call per sentence vs batched per paragraph | per sentence |
| ⑦ | Stop rule: article only vs every paragraph | article only |
| ⑦ | Max share of tokens changed | 15% |
| Lab | Reader generator: ability, slope, noise (topic words, inflated Known) | A2 / B1 / B2 |
| Lab | Article mix, review sample size | news, fiction, wiki; 50 |

Starting values are guesses. The first lab runs decide them. The parameters
expected to matter most: the definition of known (②), the synonym ranking
weights (④), the English-similarity thresholds (⑤), and the rewrite trigger
K (⑥).

## 5. Lab

- **Grid:** articles (10–20 across news, fiction, Wikipedia) × readers
  (simulated A2/B1/B2, messy variants, the maintainer's export) × parameter sets
  × the four baselines (R5).
- **Simulated readers:** sample known words with
  `P(known | z) = σ(a · (z − θ))` from the frequency packs, then add noise:
  extra topic words, a share of inflated Known, unseen common words.
- **Metrics:** coverage reached (text, with glosses), edits by rung, LLM
  calls per 1,000 words, share of tokens changed, EN similarity, new grammar
  errors, sentence length and clause depth.
- **Gold set:** the maintainer marks 50–100 before/after pairs (meaning kept?
  natural German? easier?). Used to set the ⑤ thresholds and to check
  Claude's review agrees with the maintainer before trusting it at scale.
- **Hold-out:** tune on article set A, report on set B.
- **Claude review:** a sample of edits per run, plus the aggregate report
  with suggested parameter changes. Suggestions are tested on set A, never B.

## 6. Relation to the comprehension formula

Only `known()` in ② changes: from 0/1 to the v0 probability of not knowing
a word (level, Zipf frequency, fitted ability, encounters). Coverage becomes
expected coverage `1 − Σp / N`; protection in ③ can use the fitted ability
`θ` (protect words near the reader's frontier). Nothing else in the
pipeline depends on which `known()` is used.

## 7. Phases

1. **Statistics only:** ①–⑤ and ⑦–⑧ with deletion and synonyms, simulated
   readers, baselines "no change" and "gloss only". Answers: how far do
   synonyms alone get toward 98%?
2. **Local LLM:** ⑥ steps 1–3, plus the one-shot LLM baseline.
3. **Calibration:** gold set, thresholds, Claude review, hold-out report.
4. **Decision:** whether and where to ship (extension, app, or neither).

## 8. Open items and risks

- **Licences.** OpenThesaurus (check terms before anything ships; fine for
  a local lab), LanguageTool (LGPL, local server), Leipzig frequency data
  (CC BY, already used).
- **Headless Apple Translation on macOS.** Unverified whether the
  Translation framework can run from a script without an app window. If
  not, the lab uses an open MT model and the app path is checked separately.
- **German re-inflection** in ④c is the expected hard part; v1 only accepts
  swaps that need no agreement change.
- **Sense errors** from synonym lists (one lemma, several meanings) should
  fail ⑤'s EN comparison; the LLM fit check is the backstop.
- **Metric gaming.** Tuning can overfit to chrF, LanguageTool and Claude's
  verdicts; the gold set and hold-out are the guard.
- **98% by count is not 98% felt.** Only reading the output answers that.
- **Copyright.** Rewritten articles stay personal and local; no sharing.

## 9. Phase 1 results (2026-12-13)

Lab: `scripts/lab.py`. Six texts (four Wikipedia extracts, Kafka's
*Die Verwandlung* opening, Grimm's *Rumpelstilzchen* 1857), ~800–900 words
each, target 98%. Readers: simulated A2/B1/B2 and the maintainer's real export
(about 13,500 entries; known = level 3+, the maintainer's own judgement, with 4+ and
Known-only as comparisons).

**Coverage, maintainer's vocabulary, level 3+ known, cheap checks on:**

| Text | Before | After edits | Glosses still needed for 98% |
|---|---|---|---|
| Rumpelstilzchen | 94.9% | 95.8% | 10 (from 18) |
| Kafka | 79.7% | 83.9% | 110 (from 145) |
| Berliner Mauer | 70.2% | 76.6% | 112 (from 153) |
| Energiewende | 64.2% | 73.9% | 130 (from 188) |
| Deutsche Bahn | 63.5% | 70.4% | 104 (from 139) |
| Honigbiene | 65.6% | 71.4% | 126 (from 164) |

**Simulated readers:** mean gain +4.9 points with checks, +8.5 points with
every check off (the ceiling for statistics alone). No text reached 98% in
any configuration; the best ceiling was 93.4% (Berliner Mauer, B2).

**Where the unknown lemmas went** (maintainer, level 3+, all texts, 883 lemmas):
no synonym in OpenThesaurus 27%; synonyms exist but none known 20%;
replaced or deleted 27%; rejected by the meaning checks 11%; noun gender
mismatch 7%; other grammar/form 8%. Supply, not the checks, is the main
limit: half the unknown words have no known synonym at all.

**Precision** (hand review of ~45 accepted edits, Berliner Mauer, maintainer
level 3+): roughly 1 in 4 wrong. Failure types and the cheap fix for each:

| Failure | Example | Fix |
|---|---|---|
| Quoted term edited | „antifaschistischer Schutzwall“ → „Wall“ | Never edit inside quotation marks |
| MT repaired the error (identical English) | *Zusammenbruch* → *Einbruch*, *Zahl* → *Nummer* | Identical English is not evidence; add a bilingual-dictionary overlap check (WikDict) |
| Word diff picked up MT rewording | *bestreiten* → *bezahlen* (span 0.55) | Restrict the diff to the edited token's neighbourhood |
| Poor collocation | *eine gesamte Kontrolle*, *wurde traditionell* | Neighbour co-occurrence from Leipzig `co_n` |
| Contrast or form lost | *Ostteil* → *Teil*; *erhalten* (inf.) → *gewahrt* | Keep Ost-/West-/Nord-/Süd- modifiers; reject inf./participle-identical forms |

R1 (one replacement per lemma) pushed the pipeline down the candidate list
to weak synonyms that pass everywhere (*komplett* failed once, *gesamt*
was used throughout). Prefer the best candidate where it passes, gloss the
rest.

**Readout.** Statistics alone cut the glosses needed by a quarter to a
third and are cheap, but they don't take authentic text from 65–80% to
98%. The realistic statistical case is the last mile: a text already at
~93–95% plus about ten glosses. Closing a 20–30 point gap is a rewrite
(phase 2) or a text-choice problem (the comprehension estimate), not a
word-swap problem. A real export also shows the cost of stale levels: common words sit at
level 1 or are unsaved, which a comprehension model's probabilities and
personal fit address.

## 10. Review fixes, nouns and compression (2026-12-13, second pass)

Same six texts, maintainer's vocabulary, level 3+ known.

**Fixes** (the §9 table, plus: a term quoted once is protected everywhere;
no deleting capitalised mid-sentence "adjectives", which are nouns). On
Berliner Mauer, accepted edits fell from 50 to 28–32 and the hand-reviewed
error rate from about 1 in 4 to about 1 in 7. What still gets through is
sense and register (*stoppen* → *halten*, *gebräuchlich* → *gewöhnlich*):
the job for the phase 2 fit check. Across six texts the dictionary sense
check is now the main filter (390 rejections against 187 accepted edits).

**Where the unknown words come from.** "No synonym" is mostly the words, not
OpenThesaurus: 75% are nouns, two thirds rare (*Varroamilbe*,
*Wärmepumpe*). A share is our lemmatizer (participle adjectives,
zu-infinitives, old spellings). "No known synonym" is the opposite: common
core words (*Grenze*, *Zustand*, *dauern*) the reader should learn; gloss,
don't swap. After replacement, 60–70% of what's left unknown is nouns.

**Cheap noun rules** (reported, off by default), coverage gain after
replacement:

| Rule | Gain |
|---|---|
| Cognates known (WikDict gloss spelled alike) | 0–2.3 pts |
| Rare nouns (Zipf < 3) out of the count, like names | 0.3–6.4 pts |
| Transparent compounds (both parts known) known | 0–2.4 pts |
| A repeated unknown noun covered after its first gloss | 0.1–8.9 pts |

**Compression** (parentheticals, then TextRank ÷ unknown words, 70% of
tokens kept):

| Text | Start | Replace | Compress | Compress → replace | Replace → compress |
|---|---|---|---|---|---|
| Rumpelstilzchen | 95.2% | 95.6% (3 edits) | 96.9% | 97.0% (1) | 97.0% (3) |
| Kafka | 79.7% | 82.8% (29) | 82.7% | 85.5% (19) | 85.5% (29) |
| Berliner Mauer | 70.2% | 73.6% (28) | 71.5% | 75.1% (22) | 75.3% (28) |
| Deutsche Bahn | 63.5% | 67.8% (30) | 64.4% | 68.1% (18) | 69.0% (30) |
| Energiewende | 64.2% | 71.1% (66) | 65.0% | 73.8% (58) | 72.0% (66) |
| Honigbiene | 65.8% | 69.1% (31) | 68.0% | 70.9% (18) | 71.6% (31) |

- **Order:** the two combinations land within a point of each other;
  compress-first needs 10–40% fewer edits, so fewer chances to be wrong.
  Compress first.
- **On Wikipedia, compression mostly shortens:** +1–2 points of coverage on
  its own, because unknown words are spread evenly, but 30–40% fewer
  glosses to reach the target.
- **On fiction it breaks the story.** *Rumpelstilzchen* lost the king's
  demand, the queen's bargain and the three-day deadline; "1 gloss to 98%"
  there is not a usable result. For narrative, drop parentheticals only, or
  offer sentence dropping as an explicit "summary" mode.
- **The retention score doesn't work.** Mean English sentence-embedding
  cosine stays at 0.975–0.99 whatever is dropped. Needs a better measure
  (TextRank mass kept, named entities and numbers kept, or a review).

## 11. Defaults after the second pass, and frequency swaps (2026-12-13)

Maintainer's decisions: the two noun rules are on by default (rare nouns out of
the count; repeated unknown nouns glossed once). Compression is an optional
flag, off by default (it breaks stories), and always runs *before*
replacement: fewer edits, less risk. The caller decides when to compress
(news, Wikipedia); the lab doesn't guess. The compression algorithm was
upgraded within the classical family (word-vector TextRank, paragraph-lead
bonus, MMR, cost-scaled greedy, reference guard); no extractive method,
classical or neural, preserves a story's causal chain, so stories stay
uncompressed and "retell at my level" belongs to phase 2.

Maintainer's vocabulary, level 3+, with the noun rules:

| Text | Start | Replace | Compress → replace |
|---|---|---|---|
| Rumpelstilzchen | 95.7% | 95.9% (2 edits, 11 glosses) | — (story) |
| Kafka | 83.0% | 86.0% (28, 92) | — (story) |
| Berliner Mauer | 78.3% | 82.0% (27, 95) | 82.5% (16, 68) |
| Deutsche Bahn | 76.7% | 80.5% (27, 89) | 80.5% (19, 65) |
| Energiewende | 72.8% | 78.9% (63, 118) | 80.7% (57, 84) |
| Honigbiene | 77.0% | 80.6% (28, 97) | 80.7% (19, 78) |

Compression keeps 75–82% of sentence importance in ~73% of the tokens,
but only 61–91% of names and numbers on Wikipedia.

**Frequency swaps** (`frequency_swaps`, off): the interim stand-in for the
comprehension formula. An unknown synonym that is clearly more common
(+0.5 Zipf) and common in itself (Zipf ≥ 4) may replace an unknown word
with no known synonym. Smoke run (Berliner Mauer, Energiewende): 6 edits,
mean gain 0.6–0.8 Zipf, 57 candidates rejected by the checks; 4 of 5
distinct swaps good (*herbeiführen* → *bewirken*, *Erdöl* → *Öl*,
*Realisierung* → *Umsetzung*, *zukünftig* → *künftig*), 1 wrong sense
(*ablösen* → *entfernen*). `understand_score()` is the hook for the formula.

## 12. Matching dictionary glosses by meaning (2026-12-13)

The exact-word dictionary check rejected some good synonyms because
WikDict's gloss lists are short (*steigern* "increase" vs *erhöhen* "raise,
rise"). Built: `dict_match=embedding` compares the original's in-sentence
glosses with the candidate's by the best cosine of the cached English
sentence model (exact match first as a shortcut; glosses over three words
dropped). Hand calibration on 24 pairs suggested 0.6 recovers 2 of 4 lost
good swaps and admits no bad one.

On the six texts (maintainer, level 3+, noun rules on) it added +0.0–0.4 points
and 12 swaps (17 with frequency swaps). Of 11 distinct new pairs, 6 good,
1 borderline, 4 wrong: *Rad* → *Fahrrad* (Grimm's spinning wheel),
*wesentliche Mengen* → *wichtige Mengen*, *Strom erzeugen* → *schaffen*,
*Unabhängigkeit* → *Freiheit*. Good and bad scores overlap (0.61–0.79), so
no threshold separates them. With frequency swaps it did recover
*steigern* → *erhöhen* and *ablösen* → *ersetzen*, but also admitted
*ferner* → *zumal*.

Decision: default back to `exact`; `embedding` stays as an option. The
remaining errors are about context and collocation, which a comparison of
two dictionary entries can't see: the phase 2 fit check.

## 13. More statistical approaches (2026-12-13)

Maintainer's scope: build A–D below. Tabled: retrieving simpler sentences from a
corpus; ordering a pool of texts; **mixing English words into the German
(diglot weave) — interesting, revisit later**. Backlog: PPDB German
paraphrases, DEplain-learned simplification pairs, "guessable from context",
reading-history encounters.

**A. Trigram language model** (`ngram.py`, `build_ngrams.py`): Stupid
Backoff (Brants et al. 2007) over 5M Leipzig sentences (news 2022–2024, web
2021, mixed 2011; no Wikipedia, test sentences skipped), 68M tokens, 155 MB,
built in about a minute with numpy-packed keys. Raw scores favour common
words, so the check is SLOR-normalised (Pauls & Klein 2012). Calibrated on
49 reviewed swaps: at −1.0 it rejects 6 of 21 bad and 2 of 28 good. In the
full run about 15 of its 18 rejections were right (*Leiter* → *Punkt*,
*betreibt* → *praktiziert*, *Kernenergie* → *Energie*, *Übergang* → *Gang*);
wrong: *Leiter* → *Chef*, *geschah* → *passierte*, *Auswahl* → *Selektion*.
It can't catch fluent-but-wrong swaps (*gab ihr Fahrrad*, *Strom schaffen*).

**B. Broader nouns** (Odenet hypernyms, ≤ 2 levels, same gender): 6 of 7
accepted swaps wrong (*Fleiß* → *Spaß*, *Widerstand* → *Krieg*, *Meldung* →
*Bitte*); only *Aktiengesellschaft* → *Firma* fine. Off by default.

**C. Word families** (un-, -ung, -keit, -bar, -in, participles): on by
default since §14.

**D. Pre-teaching:** per text, learning the top 10 uncovered words adds
1–4 points on top of the edits; a shared 25-word list across the six texts
adds 1.1–3.5 points per text.

## 14. Core coverage (maintainer, 2026-12-13)

Most of the maintainer's remaining unknown words are common, not rare: of ~1,180
unknown tokens, 559 had Zipf ≥ 3.5, and of those 52% were unsaved and 41%
at LingQ level 1. Their own list knows 96% of saved words with Zipf ≥ 5.5
and 76% at 5–5.5. So 98% can't come from ignoring rare words alone, and
the 98% research measured rare words specifically, so "core" coverage is
reported next to full coverage.

Defaults: set aside rare (Zipf < 3) nouns, adjectives and adverbs (not
verbs) and acronyms; count as known cognates, word families (with
participles) and words with Zipf ≥ 5.0. Every rule is a switch.

Maintainer's vocabulary, level 3+, all defaults (broader nouns were still on in
this run and contributed 2–7 edits; now off):

| Text | Full start | Core start | Core after edits | Glosses for 98% | With compression |
|---|---|---|---|---|---|
| Rumpelstilzchen | 95.2% | 96.4% | 96.6% | 5 | (story) |
| Kafka | 79.7% | 87.9% | 90.2% | 57 | (story) |
| Berliner Mauer | 70.2% | 86.8% | 89.3% | 55 | 91.4%, 30 glosses |
| Deutsche Bahn | 63.5% | 85.0% | 86.8% | 58 | 88.5%, 37 |
| Energiewende | 64.2% | 82.1% | 85.6% | 75 | 86.3%, 59 |
| Honigbiene | 65.8% | 86.0% | 88.1% | 57 | 88.7%, 45 |

## 15. Checking the numbers: Deutsche Bahn word by word (2026-12-13)

The §14 jump (Deutsche Bahn 63.5% → 85%) came mostly from counting rules,
so every word was checked. Solid: the maintainer's list (63.5%), cognates,
word families, repeat nouns after one gloss. Debatable: the rare-word rule
had set aside 43 tokens, mostly compounds of parts the reader doesn't know
(*Schienengüterverkehr*, *Eisenbahninfrastruktur*), plus spaCy-truncated
lemmas (*Transportkonzer*); the floor leaned on news-only words
(*vorsitzend*, *Konzern*). Edits: deletions changed facts
(*stellvertretende Vorsitzende* → *Vorsitzende*, *belgischen*/*tschechischen*
dropped from a comparison).

Fixes, each found by reviewing the output:
- Restrictive adjectives are never deleted (nationality and
  -isch/-al/-ell/-är/-iv/-eigen words, *stellvertretend*, *ehemalig* …,
  checked on lemma and word form) nor adjective+noun pairs that recur in the
  corpus (*kombinierter Verkehr*).
- A rare compound is set aside only if the reader knows its head.
- Truncated lemmas are repaired from the surface form; sentence-initial
  capitalised adjectives get their base lemma.
- The floor needs a word common in news *and* general German
  (`build_general.py`, web + mixed corpora).
- Compound splits: the modifier must be common as a noun/adjective/verb
  stem, not a name (*Tran|sport*) nor a preposition or particle
  (*Vor|stand*); it may drop -e (*Grenz|anlage*) or be a compound itself.
- No compound cut when the text has sibling compounds on the same head or
  the compound is a list item (*Windenergie, Sonnenenergie* → *Energie,
  Energie*; *Kernkraftwerke* → *Werke*). Prepositions are never synonyms
  (*vorher* → *vor*).

Final (v9), maintainer's vocabulary, level 3+:

| Text | Full | Core start | Core after edits | Edits | Glosses for 98% | Compress → replace |
|---|---|---|---|---|---|---|
| Rumpelstilzchen | 95.2% | 96.3% | 96.5% | 2 | 6 | (story) |
| Kafka | 79.7% | 86.4% | 88.5% | 18 | 71 | (story) |
| Berliner Mauer | 70.2% | 84.3% | 86.3% | 14 | 75 | 88.0%, 47 glosses |
| Deutsche Bahn | 63.5% | 80.8% | 81.5% | 6 | 94 | 82.9%, 60 |
| Energiewende | 64.2% | 79.2% | 81.5% | 22 | 109 | 81.6%, 80 |
| Honigbiene | 65.8% | 83.7% | 85.4% | 13 | 79 | 85.3%, 67 |

Edit review: Deutsche Bahn 5 of 6 good (*Geschäftsfeld* → *Feld* wrong);
Energiewende about 20 of 22 (*steigern* → *verbessern* wrong sense,
*nachhaltigen* deletion borderline). What remains are fluent swaps with a
slightly wrong sense: phase 2's job.

## 16. Which words stay unknown: learning value (2026-12-13)

Question (maintainer): a text at 97% shouldn't be pushed to 100%; which words
should stay to keep ~98%? Already true: the loop stops at the target and a
text at or above it isn't edited. The gap: edits went to the words most
frequent in the text first (often the most learnable), and the 2% budget
only kept Zipf ≥ 4 words repeated 3+ times, so what stayed unknown was
whatever lacked a synonym.

Now every unknown word gets a learning value (weights invented):
Zipf (mean of news and general German) + 0.5 × repeats in the text (capped
at 4) + 1 if saved in LingQ below the known cut-off − 2 if rare (Zipf < 3).
The budget keeps the highest-value words (value ≥ 4) up to 2% of the text,
glossed to learn (`learning_glosses`, not counted toward the target).
Edits go to the lowest-value words first; near the target the edit that
lands closest is picked. Legacy behaviour: `edit_order=count`,
`protect_mode=legacy`.

Example (maintainer, level 3+). Energiewende keeps *vollständig, nachhaltig,
wesentlich, bezeichnen, abschließen, unabhängig, Menge, angesichts,
vorhanden, beachten* and edits *gelingend, volkswirtschaftlich, fortan,
verbleiben, heutzutage*; the old order edited *vollständig*, *nachhaltig*,
*wesentlich*. Mean value of edited words 5.96 → 5.24 (Kafka 5.04 → 4.75).

Regression (`test_regression.py`, baselines frozen from the pre-feature
code: simulated B1 committed, maintainer's list in data/): starting coverage
identical on 12 reader × text runs; legacy settings reproduce the baseline;
defaults vs legacy: coverage 0 to −1.0 point (within the 2% kept on
purpose), glosses to the target −4 to +4 (plus 6–15 learning glosses),
mean value of the words left unknown up or equal everywhere.

## 17. First LLM trial: Haiku rewriting Deutsche Bahn (2026-12-13)

Maintainer's request: delegate a few rounds to a Haiku model. Setup: Claude Haiku
as a subagent, the original article (one paragraph per line), `score.py`
(core/full coverage and the uncovered words with paragraph numbers; reads
the maintainer's list locally, prints no vocabulary), up to 4 rounds, keep every
fact, name and number. It was told not to open the vocabulary file.

| | Core | Full |
|---|---|---|
| Original | 80.8% | 63.5% |
| Statistical pipeline (§15) | 81.5% | ~65% |
| Haiku round 1 / 2 / 3 | 94.1% / 97.5% / **98.2%** | 81.0% / 87.0% / **87.6%** |

Verified independently (`score.py`, `check_rewrite.py`, reading the
flagged paragraphs): correct German (LanguageTool: one style note), facts
mostly kept, 15% longer (593 → 679 counted words). Losses: *Vorstand* and
*Vorstandsvorsitzender* both → *Chef*; *betreibt* → *hat*; "die alten
Gleise" added; two parentheticals dropped. Sentence-level English cosine
underrates good paraphrases (0.45–0.63 on paragraphs that read fine), so a
rewrite needs an LLM or human review, not the swap-level check.

Takeaways: the LLM closes the gap statistics can't (80.8 → 98.2 vs → 81.5);
it also removes the words worth learning (*betreiben*, *vertreten*,
*Aktionär*), so the hybrid is: the pipeline chooses the learning budget
(§16) and the LLM must keep those words and rewrite the rest; verification
of rewrites is the phase 2 fit/review step.

## 18. Reviewing rewrites: facts, claims, grammar (2026-12-13)

The swap-level check (English cosine) fails on rewrites both ways: a good
paraphrase changes all the wording (false alarms) and a changed role or
number barely moves a paragraph embedding (misses). `review.py` asks
instead whether the same facts are there and nothing extra; all local:

1. **Fact inventory** (deterministic): people, organisations, places
   (matched across inflection and hyphens), numbers, number + unit pairs,
   quoted terms, and **roles** mapped to canonical ones (board member,
   board chair, chair, deputy, representative, supervisory board, works
   council, state secretary; phrase forms like *Vorsitzender des
   Vorstands* included). A new number is fine only inside a supported
   sentence (*die Hälfte* → *50 Prozent*).
2. **Claims**: each clause translated to English and checked both ways
   with a local NLI classifier (DeBERTa-v3-large, MNLI/FEVER/ANLI/LingNLI/
   WANLI; classifies, can't write): original ⇐ rewrite (lost: entailment
   < 0.05; changed: contradiction ≥ 0.9) and rewrite ⇐ original (added).
   Verbless list entries are left to the fact checks (translation turned
   *Chef des Gesamtbetriebsrats* into "CEO"). The multilingual German NLI
   model was tried first and called *die Hälfte* vs *50 Prozent* a
   contradiction.
3. **Grammar**: LanguageTool, new errors only (repetition style ignored).

Calibrated (`calibrate_review.py`) against hand labels of the Haiku round-3
rewrite (10 of 29 paragraphs with a real problem, labelled before tuning):

| Review | Real problems caught | False alarms |
|---|---|---|
| Old English-cosine check | 4/10 | 2 |
| Facts + roles only | 8/10 | 3 |
| All three layers | 10/10 (9 for the right reason) | 6 |

**Feedback loop.** The review's per-paragraph notes went back to Haiku,
which revised only the flagged paragraphs (71 s), fixing 13 of 14 and
calling one a false alarm (correctly). Paragraphs passing: 13 → 23 of 29.
Real problems by reading: 10 → 1 (*betreibt* → *hat* in para 2, which the
review flags only for an unrelated, false reason). Core coverage 98.2% →
95.3%: meaning came first.

Limits: entailment over machine translation still misreads some long
paraphrased sentences (4–5 false alarms per article); a verb's nuance
(*operates* vs *has*) slips through; calibrated on one article. Next: a
coverage round with the reviewer in the loop, and a gold set over more
texts.

## 19. Apple's on-device model vs Haiku (2026-12-13)

Same article (Deutsche Bahn), same scorer and reviewer. Apple's
FoundationModels model (~3B, built into macOS 26, German supported) via a
Swift bridge (`swift/applefm/`), driven by `apple_rewrite.py`: paragraph by
paragraph (small context window), given only that paragraph's uncovered
words, greedy sampling, 3 rounds, then one review-and-fix round. 101 calls,
~4 minutes of model time, 2 failed calls (kept the previous text).

| | Apple on-device | Haiku (§17–18) |
|---|---|---|
| Core coverage, rounds 1 / 2 / 3 | 85.7% / 87.5% / 87.5% (plateau) | 94.1% / 97.5% / 98.2% |
| Review pass before the fix round | 9/29 | 13/29 |
| After one fix round | 22/29, core **82.3%** | 23/29, core 95.3% |

Reading the output: rewrites add false facts (*Züge und Straßenbahnen*;
contracts with the public sector → *mit der Stadt*), drop facts, and slip
on grammar (*ein Aktiengesellschaft*); roles still collapse into *Chef*.
The fix round mostly copied the original back (so it passes trivially,
hence the coverage fall) or glued original and rewrite together, and added
new errors (*stellvertretende Staatssekretärin*; works-council chair →
*Chefin des Vorstandes*). The 22/29 is therefore not real repair.

Fairness: one prompt design, no article context, one attempt per
paragraph; Haiku worked agentically over the whole article with the
scorer. Better prompts and structured output (@Generable) would help, but
the gap is large. Implication for the app: the on-device model suits
narrow, checkable tasks (a yes/no fit check on one swap, choosing among
listed candidates, one short sentence), not free paragraph rewriting;
rewriting belongs to a stronger model (cloud, or a larger local model).

## 20. On-device, the checks decide (2026-12-13)

Maintainer's direction: statistical checks as much as possible, as little and as
small an LLM as possible; Haiku server-side is the interim; lay the ground
for all-local. Cheap steps first.

**A. Sentence rewriter** (`apple_sentence.py`, Apple's on-device model via
`applefm` in rewrite mode). The model only proposes: per sentence greedy +
4 samples, each a sentence and an explicit replacement list (also applied
by us). Numbers masked as placeholders; learning-budget words (§16) and
roles named as keep-words; neighbour sentences as context; a term memory
for consistent wording. Every candidate passes a counted gate funnel;
the best survivor is accepted, otherwise the sentence stays.

The first run let broken German through ("Millionen Millionen", "wurde
wurde", "Aktionare", "Companies", "dem belgien Eisenbahnnetz"): the grammar
gate skipped spelling/repetition categories and the NLI gate reads machine
translation, which repairs broken German. Added (strict, rewrite and review
only; the swap pipeline is unchanged): LanguageTool with all categories
(new errors only) and `checks.german_sanity` (no new repeated words; every
new word attested in German resources or a compound of attested parts).

| Deutsche Bahn, maintainer's list | Core | Changes | Good on reading |
|---|---|---|---|
| Statistics only (§15) | 81.5% | 6 word edits | 5/6 |
| Apple + gates, first run | 85.8% | 33 sentences | about half |
| **Apple + strict gates** | **84.4%** | 22 sentences | **about 17/22** |
| Haiku + review loop (§18) | 95.3% | full rewrite | 1 problem left |

Funnel (strict run, 1,006 candidates): duplicates 224, degenerate 158,
placeholders 128, facts/roles 141, no coverage gain 154, German sanity 46,
grammar 38, n-gram fit 17, NLI 66; passed 34 (3.4%); 22 accepted. Still
through: agreement errors LanguageTool misses in long sentences (*gab es
der „Bahnbeirat“*, *Die Passagiere half*), a reversed relation, and
*Schieneninfrastruktur* → *Eisenbahnausrüstung*. 210 model calls, ~23
minutes of model time.

**B. The model as a yes/no sense judge** (`judge_eval.py`, the 49 labelled
swaps): 69% accuracy with English instructions (14/21 bad caught, 8/28 good
rejected), 57% with German (says no to almost everything); votes over 5
samples never change the answer. It still accepts *Rad* → *Fahrrad*. Not
usable as a gate.

Readout: the gates make on-device rewriting reasonably safe but the 3B
model proposes too few good candidates (3%), so the gain is small. Next,
in order of cost: let the model choose only lemmas and inflect them with
the morph table (no model-written grammar); a spaCy agreement check; then
a stronger local model (open 7–8B via Ollama, with lexically constrained
decoding); an adapter distilled from reviewed Haiku output is the long-term
route for Apple's model.

## 21. The model picks the word, our code does the grammar (2026-12-13)

Maintainer's direction: get the most out of Apple's model plus deterministic
checks before trying a stronger local model.

**Agreement check** (`agreement.py`, no model): on spaCy's parse,
subject–verb number/person, noun-phrase case/number/gender (gender only in
the singular), and missing adjective endings before a noun; only errors
new versus the original count. Catches the errors that slipped past
LanguageTool in §20 (*Die Passagiere half*, *ein Aktiengesellschaft*, *dem
tschechisch ČD-Netz*); can't see case required by a verb (*gab es der
Bahnbeirat*). Applied to model-proposed swaps, the reviewer and the
sentence rewriter; optional (`agreement_check`) for the rest.

**Model proposals** (`propose.py`, `lab.py --llm apple`): the model
only names up to three simple words for an unknown word in its sentence
(3 samples); we normalise them (one word, spaCy base form, attested, not
the word itself) and they enter the swap pipeline like thesaurus
synonyms: reader must know them, the morph table inflects them, every
check applies.

| Maintainer's list | Statistics only | + model proposals |
|---|---|---|
| Deutsche Bahn | 81.5% | 81.6% |
| Energiewende | 81.5% | 80.8% |

About 140 proposal checks across the two texts, most rejected by the
dictionary-sense check; 6 accepted, 1 good (*Ursprünge* → *Anfänge*). The
rest are the bare stem of a prefixed verb (*beitragen* → *tragen*,
*zurücklegen* → *legen*, as with *erbringen* → *bringen* in §9) or a wrong
sense (*transportierten* → *führten*, *Stromerzeugung* → *Energie*). A
deterministic rule now blocks bare-stem verb proposals (`bare_stem_of`);
applying it to thesaurus swaps too would help (§9) but changes the
statistical baseline, so it's left to the maintainer.

Readout (§20–21): with Apple's ~3B model, neither free rewriting under
gates (+3.6 points, ~1 in 4 accepted changes still wrong) nor word
proposals (no gain) moves coverage much; the deterministic checks hold
precision, but the model doesn't supply enough good candidates. The
agreement check and the gate funnel stay useful for any stronger model.
Next, when wanted: an open 7–8B model locally (Ollama), Haiku server-side
as the interim.

## 22. Round-trip translation as a paraphraser, no LLM (2026-12-13)

`pivot_sentence.py`: German → English (3-best) → German (4-best each)
with two small opus-mt models (~300 MB each, local, deterministic), up to
12 paraphrases per sentence, through the same gates as §20–21
(degenerate, facts/roles, coverage gain, German sanity, strict
LanguageTool, agreement, n-gram fit, NLI both ways). Translation models
tend to return the most common phrasing, which is what we want.

| Deutsche Bahn, maintainer's list | Core | Changes | Good on reading | Time |
|---|---|---|---|---|
| Statistics only (§15) | 81.5% | 6 words | 5/6 | ~1 min |
| Apple on-device + gates (§20) | 84.4% | 22 sentences | ~17/22 | ~27 min |
| **Round trip + gates** | **84.4%** | 23 sentences | **20/23** | **~5 min** |
| Haiku + review (§18) | 95.3% | full rewrite | 1 problem left | cloud |

Funnel: 904 candidates; no coverage gain 434, facts/roles 269, German
sanity 56, agreement 31, degenerate 20, n-gram 18, NLI 7, grammar 6;
63 passed (7%, vs 3.4% for Apple's model); 23 accepted. Output is clean
German, and it kept a role distinction the LLMs lost (*Mitglied des
Vorstands für Regionalverkehr, auch Vorsitzender des Vorstands*).

Errors through: *Kapital* → *Hauptstadt* (capital → capital city),
*Personennahverkehr* → *Personenfernverkehr*, one garbled title. The
meaning checks share the translator's blind spots (the candidate goes
back to the same English). Cheap fixes for later: anchor every changed
content word to a dictionary relation of a removed word (Nah-/Fernverkehr
share none), and verify through an independent translation path (e.g.
Apple's on-device Translation framework).

Readout: the best fully local, no-LLM option so far; same coverage as the
on-device model with fewer errors, 6× faster. Worth trying stacked on the
statistical swaps.

## 23. The on-device stack, its speed, and what each shortcut costs (2026-12-13)

**Two fixes for the round trip's known errors (§22).**

- *Lexical anchoring* (`anchor.py`). Every noun a paraphrase adds must be
  related to a content word it removed: same lemma, an OpenThesaurus
  synonym, a compound part or a shared head, a word-family relative, or at
  least two shared WikDict translations (one shared gloss is how *Kapital*
  and *Hauptstadt* meet). Only nouns below Zipf 5 need an anchor: verbs and
  adjectives paraphrase freely (*bezuschussen* → *unterstützen*) and common
  nouns (*Jahr*, *Teil*) are scaffolding. Calibrated on the 23 sentences
  §22 accepted: it rejects *Kapital* → *Hauptstadt* and
  *Personennahverkehr* → *Personenfernverkehr*, and keeps the good ones.
- *An independent translator for the meaning check.* The paraphrases come
  from opus-mt, so the claims check now translates through Apple's
  on-device Translation framework (`swift/appletranslate`, headless on
  macOS 26) and runs NLI both ways on that English.

**Stacked: statistics, then the round trip** (`local_pipeline.py`,
Deutsche Bahn, maintainer's list): core 80.8% → 81.1% after statistics
(4 edits; less than §15's 81.5% because §16's learning budget now keeps
the most learnable words) → **83.8%** after the round trip, 13 sentences,
**13/13 good on reading**; review 27/29 paragraphs.

**Speed.** The first stacked run took 306 s: paraphrase generation 111 s
(opus-mt n-best, one sentence at a time), Apple Translation 39 s,
LanguageTool 36 s in the gates + 11 s in the review, review 31 s,
statistics 26 s, NLI 15 s, spaCy 15 s, coverage recounts 12 s, n-gram 10 s.
Changes, and whether each can change the output:

| Change | Can change output? | Switch back | Measured (DB, EW = Energiewende) |
|---|---|---|---|
| Parse candidates in one spaCy batch | No (same parser, same input) | — | PyTorch + exhaustive reproduces the original run 13/13 |
| Recount article coverage only after a change | No (nothing changed in between) | — | same |
| Cheap gates on every candidate, expensive ones after | No for the set that passes | — | same |
| Generate a round's paraphrases in one batch | No (a sentence changes at most once per round) | — | same |
| Review only on request | Never changes the text | `--review` | — |
| Stop at the first candidate passing the expensive gates, in (coverage gain, n-gram fit) order | Ties only | `--exhaustive` | DB: 1 of 13 (PyTorch) and 1 of 17 (int8) sentences differ, both versions fine; EW: identical |
| CTranslate2 **int8** paraphraser | **Yes** | `--generator hf` / `ct2-fp32` | DB: 17 sentences, 83.6% (PyTorch: 13, 83.8%); EW: 5 sentences, 81.2% (3, 81.1%). **6 wrong + 2 borderline of 22, vs 1 wrong of 16** |
| CTranslate2 **float32** paraphraser | Barely | `--generator hf` | DB: 12 sentences, all identical to PyTorch's; EW: 3, identical |

So the cost is int8 quantization, not CTranslate2, batching or the lazy
gates. Worse, **int8 output depends on which sentences share a batch**:
paraphrasing 12 sentences alone vs together gave the same n-best lists for
only 3 of them (float32: 12 of 12), so two int8 runs of the same article
can differ (17 vs 13 sentences accepted on DB) whenever anything upstream
reshuffles the batches. Float32 keeps PyTorch's output, batch-invariant, at
284 MB per model instead of 73 MB. (int16, 143 MB, isn't supported by
CTranslate2's CPU backend on Apple silicon.)

**Timings, clean** (Deutsche Bahn, nothing else running, M-series Mac,
review off; seconds):

| Configuration | Total | Round trip | Generation | LanguageTool | Apple Translation | NLI | Cheap gates | Statistics | Load |
|---|---|---|---|---|---|---|---|---|---|
| PyTorch, exhaustive (the original, minus review) | 224 | 177 | 81 | 36 | 32 | 11 | 14 | 31 | 16 |
| PyTorch, lazy | 196 | 155 | 80 | 26 | 23 | 10 | 14 | 25 | 16 |
| **CTranslate2 float32, lazy (default)** | **124** | **85** | **15** | 26 | 23 | 7 | 12 | 24 | 15 |
| CTranslate2 int8, lazy | 134 | 96 | 26 | 23 | 22 | 7 | 15 | 25 | 14 |

int8 is *slower* than float32 here: CTranslate2 has no fast int8 path on
Apple silicon's CPU. Its only advantage is size, which matters for shipping
on iOS, not for this lab.

**Decision:** the default paraphraser is CTranslate2 float32
(`--generator ct2-fp32`): PyTorch's output at 1.8× the speed of the
original configuration (224 s → 124 s per article). `ct2-int8` stays as an
option for size experiments; `hf` and `--exhaustive` restore the original
exactly. What's left: LanguageTool (26 s) and Apple Translation (23 s) in
the gates, statistics (24 s, of which LanguageTool and MT are most), and
loading (15 s).

**What int8 exposed: gaps in the gates**, independent of the generator
(the same holes would let a stronger model's errors through):

| Wrong sentence (accepted) | Gate that should have caught it |
|---|---|
| DB Regio (Personen**nah**verkehr) → (Personen**fern**verkehr) | Anchoring checks only nouns *new* to the sentence; *Personenfernverkehr* was already in it. Count occurrences, not presence |
| des Gesamtbetriebsrates DB Fernverkehr AG → der DB Fernverkehr AG Gesamtbetriebsrate | German sanity accepts a compound of attested parts in a non-existent form; check the inflected form against the morph table |
| gilt **nach** dem SBB-Netz … als das viertdichteste → **Laut** dem SBB-Netz gilt die DB … | NLI both ways passed a changed relation and subject; a role/relation check on prepositions of ranking |
| reduziert den Begriff **auf** den Stromsektor → **in** den Stromsektor | Agreement and LanguageTool don't check verb–preposition valency; a valency list from the corpus (bigrams of verb + preposition) |
| eine Steigerung **auf** einen Nettozubau von 15 GW → eine Steigerung **um** 15 GW (PyTorch too) | Same: *Steigerung auf* (to) vs *um* (by) is a fact, not style |
| bis **ca.** 2030 → bis 2030; „lassen … möglich erscheinen“ → „werden … ermöglichen“ | Facts check keeps numbers, not their hedges; treat *ca./rund/etwa* next to a number as part of it |

**LanguageTool is the slowest gate and can't ship to iOS.** It's a Java
server: about 36 s of the gates' time per article, it stops after a couple
of hours under Homebrew, and it has no iOS build. Options, cheapest first:
port the German rules we actually rely on (they live in LanguageTool's
XML rule files and its disambiguator) onto our morph table, in Swift or
Rust, so it runs on device; or reuse an existing port such as nlprule (a
Rust reimplementation of LanguageTool's rule engine; to verify: its German
coverage and whether it's maintained). `agreement.py` already covers the
agreement errors LanguageTool missed (§21); a port would replace the server
for the rest. Not started.

**Also possible:** CTranslate2 has an experimental Apple GPU (MPS) backend
that it reports as often 2× faster than CPU; not tried.

## 24. An open 8B model locally: Qwen3 8B via Ollama (2026-12-13)

Qwen3 8B (Q4, Ollama, thinking off) was picked over Llama 3.1 8B on a
short faithfulness check (both ~26–27 tokens/s on the maintainer's Mac;
Qwen kept facts better). Same article, same scorer, reviewer and gates as
Apple's model (§19–21), through `ollama.py`. Model time ran alongside other
jobs, so treat times as upper bounds.

| Deutsche Bahn, maintainer's list | Core | Changes | Good on reading | Model time |
|---|---|---|---|---|
| Apple on-device, paragraphs → review → fix (§19) | 87.5% → 82.3% | rewrite | fix round mostly copied the original back | ~4 min |
| **Qwen3 8B, paragraphs → review → fix** | 88.1% → **82.0%** | rewrite | review passed 5/29 before the fix; the fix copied the original back | 5.5 min |
| Apple on-device + sentence gates (§20) | 84.4% | 22 sentences | ~17/22 | ~23 min |
| **Qwen3 8B + sentence gates** | **83.7%** | 17 sentences | **~7/17** | 34 min |
| Round trip, PyTorch/float32 (§22–23) | 83.8% | 13 sentences | 13/13 | ~5 min, no LLM |

Qwen's German is worse than its English: the sentence path accepted *Die
Reisende gaben zu 32 Prozent … bei*, *ein vom Bund gehörig
Mobilitäts-*, *im Grenzen der Gleisreform*, *Der Anteil im Lange Reisen*,
*wurden … nicht mehr in Betrieb*. Funnel: 1,010 candidates, 582
duplicates, 73 facts/roles, 68 no gain, 46 sanity, 46 grammar, 40 claims,
28 n-gram, 11 agreement; 28 passed, 17 accepted. These are agreement and
valency errors the gates miss (§23's list), in a model that makes far more
of them than the round trip does.

Readout: an open 8B model is not better than Apple's 3B one for German
rewriting here, and is slower. Neither beats the round trip on precision.
The road to closing the gap on device is better gates (§23) plus a better
candidate supplier, not a bigger general-purpose model.

## 25. Cognates, recognised properly (2026-12-13)

Maintainer's question: are words that are nearly identical to English, but
unknown, being replaced? Not if the §14 rule catches them: a cognate counts
as known, so no path (statistics, round trip, models) ever targets it. But
the §14 rule compared raw spellings (difflib ratio ≥ 0.8, 5+ letters), so
it missed German spelling conventions (*Konflikt*/conflict 0.75,
*Fotografie*/photography 0.57), skipped every short word (*Film*, *Logo*),
and took any dictionary gloss at face value: *Wende* ~ "Wend" (a Slavic
people), *Novelle* ~ "novella" where the text means a law amendment,
*flimmern* ~ "glimmer", and untranslated dictionary entries (*Jucken*).

**New rule** (`cognates.py`; `cognate_match=normalised`,
`cognate_context=true`):

1. *Spelling, normalised.* Both words are mapped onto a shared skeleton
   (umlauts, ß, sch→sh, ph→f, th→t, k/z/c/q→k, y→i, doubled letters, final
   e) and German endings onto English ones (-ität→-ity, -ie→-y,
   -ik→-ic(s), -isch→-ic(al), -ell→-al, -ur→-ure, -ismus→-ism,
   -ieren→-ate/-ize/-e, -ern→-er, -en→∅). Ratio ≥ 0.8; under 5 letters the
   skeletons must be equal. Capitalised glosses (proper nouns, untranslated
   entries) are skipped.
2. *Confirmed in context.* The sentence's machine translation (opus-mt,
   CTranslate2 float32, cached on disk) must use that English word, in any
   inflection (*richer*, *westward*, *drones*, *anti-fascist*). This is what
   keeps the looser spelling rule from admitting false friends: *Konzern*
   matches "concern" by spelling, but the translation says "group".

The §14 rule is `pipeline.LEGACY_COGNATES` (`cognate_match=raw`,
`cognate_min_len=5`, `cognate_context=false`); with it, counting reproduces
the frozen regression baselines exactly (tested).

**What changed in the count** (`scripts/compare_settings.py --a
legacy-cognates`, six texts; full coverage unchanged everywhere, since it
ignores the counting rules):

| Reader | Kafka | Rumpelstilzchen | Berliner Mauer | Deutsche Bahn | Energiewende | Honigbiene | Words gained / lost |
|---|---|---|---|---|---|---|---|
| Maintainer (level 3+) | −0.1 | +0.8 | +0.3 | +0.5 | −0.3 | +0.6 | +16 / −7 (25 / 9 tokens) |
| Simulated B1 | −0.2 | +0.8 | 0.0 | +0.3 | +0.1 | +0.6 | +13 / −6 |
| Simulated A2 | −0.4 | +1.0 | +0.3 | +0.5 | −0.3 | +0.7 | +21 / −12 |
| Simulated B2 | −0.2 | +0.8 | 0.0 | +0.5 | −0.1 | +0.6 | +11 / −5 |

(core coverage, points.) For the maintainer, read word by word:

- **Now recognised, all correct:** *spinnen* ×7 (spin), *Honig* ×3
  (honey), *Hälfte* ×2 (half), *Konflikt*, *stoppen*, *Fotografie*, *Logo*,
  *Tonne*, *designieren*, *existieren*, *Hürde*, *Effizienz*, *Ökosystem*,
  *domestizieren*, *schwärmen* (swarm), *Bettpfosten* (bedpost).
  Simulated readers add *Gold*, *Ring*, *Kontrolle*, *Finanz*, *riskieren*,
  *Biologe*, *frisch*, *wild*.
- **No longer counted, correctly:** *Wende*, *Novelle* (amendment),
  *Sicht* (point of view, not sight), *Jucken* (junk entry).
- **No longer counted, conservative:** *insofern* (translated "in this
  respect"), *Fusion* ("merger"), *flimmern* (translation didn't say
  "flicker"). Simulated readers also lose *springen* ("jumped"), *Stock*
  (beehive, mistranslated "stick"), *Basis* (the translator dropped the
  phrase), *Sorge*, *Wecker* (junk entries).

The context check is only as good as the translator: when it paraphrases
or drops a phrase (*auf Basis* → omitted), a true cognate goes
unconfirmed. Errors go in the safe direction (a word left to edit or
gloss, never a false friend counted as known).

**What it does to the statistics stage** (`lab.py`, six texts × the
maintainer and simulated B1; core coverage start → after edits, edits):

| Text · reader | §14 rule | New cognates | + adverb guard (default) |
|---|---|---|---|
| Kafka · maintainer | 86.4 → 88.2 (15) | 86.3 → 88.1 (15) | 86.3 → 88.1 (15) |
| Rumpelstilzchen · maintainer | 96.3 → 96.3 (0) | 97.1 → 97.1 (0) | 97.1 → 97.1 (0) |
| Berliner Mauer · maintainer | 84.3 → 86.3 (14) | 84.6 → 86.4 (13) | 84.6 → 86.3 (12) |
| Deutsche Bahn · maintainer | 80.8 → 81.1 (4) | 81.3 → 81.6 (4) | 81.3 → 81.6 (4) |
| Energiewende · maintainer | 79.2 → 80.5 (13) | 79.0 → 80.4 (15) | 79.0 → 80.1 (12) |
| Honigbiene · maintainer | 83.7 → 85.0 (10) | 84.3 → 85.6 (10) | 84.3 → 85.4 (9) |
| Kafka · B1 | 87.2 → 89.0 (15) | 86.9 → 88.7 (15) | 86.9 → 88.7 (15) |
| Rumpelstilzchen · B1 | 89.8 → 90.6 (6) | 90.6 → 91.4 (6) | 90.6 → 91.4 (6) |
| Berliner Mauer · B1 | 91.9 → 92.5 (4) | 91.9 → 92.5 (4) | 91.9 → 92.5 (4) |
| Deutsche Bahn · B1 | 86.3 → 87.0 (4) | 86.6 → 87.2 (3) | 86.6 → 87.2 (3) |
| Energiewende · B1 | 87.8 → 89.0 (11) | 87.9 → 89.3 (12) | 87.9 → 89.1 (10) |
| Honigbiene · B1 | 90.0 → 90.6 (4) | 90.6 → 91.2 (4) | 90.6 → 91.2 (4) |

Edits that changed with the cognate rule, read one by one:

- *stoppen* → *halten* is gone (a wrong-sense swap §10 had flagged:
  *stoppen* is now a cognate); *existieren* → *bestehen* is gone (no need).
- New: *insofern* deleted (twice) and *vorher* deleted, and *durchaus*
  deleted because the learning budget moved. The first two are **wrong**:
  *insofern … als* is a pair, and „neun Jahre **vorher** befestigt“ became
  „neun Jahre befestigt“ (earlier → for). *durchaus* is fine.

The new rule didn't cause those two errors, it uncovered them: the
deletion check (English chrF and cosine) can't see a lost "earlier" or
"from then on". So, as its own switch:

**Never delete adverbs of time, sequence, logic, frequency, scope,
negation or approximation** (`keep_meaning_adverbs`, default on; a
listed set in `pipeline.MEANING_ADVERBS`; degree and emphasis adverbs like
*durchaus*, *sehr* stay deletable). Across the 12 runs it blocked 7
deletions, all of them meaning losses on reading: *vorher* ×2 („Die
Bienenzucht vorher beruhte auf …“ → a general statement), *fortan* ×2,
*insofern* ×2, *langfristig*. Cost: 0.1–0.3 points of coverage on 3 runs.
Two of the blocked deletions (*fortan*, *langfristig*) were already in the
§16 results, so the guard also corrects the older numbers.

Net, the default against the §14 rule: −0.4 to +0.8 points of core
coverage per run, **5 wrong edits fewer** (*stoppen* → *halten*; the
deletions of *fortan* ×2, *langfristig* and Honigbiene's *vorher*, all in
the earlier results), one correct swap no longer needed (*vorher* →
*zuvor*, the word now stays), one harmless deletion added (*durchaus*), and
no new errors found on reading.

**What it does to the round trip** (`local_pipeline.py`, defaults,
maintainer):

| Article | §14 rule (float32) | New cognates + guard, no adverb gate | + adverb gate (default) |
|---|---|---|---|
| Deutsche Bahn | 80.8 → 83.6%, 12 sentences | 81.3 → 84.0%, 11 | **81.3 → 84.0%, 11, 11/11 good** |
| Energiewende | 79.2 → 81.1%, 3 | 79.0 → 81.0%, 5 | **79.0 → 80.9%, 4, 3/4 good** |

- Fewer swaps needed: *existierte* → *bestand* is gone (*existieren* is
  a cognate now).
- A paraphrase can now earn credit by using a cognate: *erzeugen* →
  *generieren* on Energiewende.
- **The guard leaked through the round trip.** With *fortan* and
  *langfristig* no longer deleted, the sentence stayed hard and the round
  trip paraphrased it, dropping *fortan* and turning *Waren … worden*
  (had been) into the counterfactual *Wären*. So the same rule is now a
  gate in every sentence rewriter (`pipeline.lost_meaning_adverbs`, under
  the same `keep_meaning_adverbs` switch): a paraphrase may not lose one of
  those adverbs unless it keeps an equivalent (`MEANING_ADVERB_GROUPS`:
  *vorher* ~ *zuvor*, *also* ~ *d. h.*, *zukünftig* ~ *in Zukunft*, *rund* ~
  *etwa*, *nicht* ~ *kein* …). First version rejected *also* → *d. h.* and
  *zukünftig* → *in Zukunft* too (2 good sentences lost); with phrase
  equivalents it rejects only the wrong one (10 and 25 candidates rejected
  on DB and Energiewende).
- Remaining wrong sentence: Energiewende's *Steigerung auf* → *um* (§23's
  valency gap), with either rule.

**Speed.** Confirming cognates in context first cost 135–200 s per article
in the round trip: every paraphrase candidate (≈900) was analysed, and
translated, on its own. Now a paraphrase reuses its source sentence's
verdicts (it keeps the meaning, so *Konflikt* stays a cognate), and only
words new to the sentence are translated, in one batch per round: output
identical to translating each candidate (11/11 and 5/5 sentences), and
the round trip back to 77 s and 56 s. Translations are cached on disk
(`data/cache/`).

Not done, worth doing next: cognate synonyms as swap targets (the
statistics stage only swaps to words the reader knows; *Auseinandersetzung*
→ *Konflikt* would count); native languages other than English (needs a
WikDict pair and a translator per language).

## 26. Cutting sentences: the denominator (2026-12-13)

Maintainer's idea: coverage is known words ÷ counted words, so besides
raising the numerator (swaps, paraphrases, cognates), drop superfluous
sentences to shrink the denominator. Compression (§10–11) already does a
version of this at a fixed 70%. How far can it go?

`scripts/trim_ceiling.py`: greedily drop the sentence that raises core
coverage most until 98%, then the same capped at 15% of the words, least
important sentences first (TextRank × lead bonus, as in compression). On
the original texts, current counting:

| Text | Maintainer: core | Words cut to reach 98% | Capped at 15%: core | B1: core | Words cut to 98% | Capped at 15% |
|---|---|---|---|---|---|---|
| Kafka | 86.3% | 89% | 88.2% | 86.9% | 88% | 89.3% |
| Rumpelstilzchen | 97.1% | 16% | **98.1%** | 90.6% | 80% | 92.1% |
| Berliner Mauer | 84.6% | 89% | 86.6% | 91.9% | 67% | 93.2% |
| Deutsche Bahn | 81.3% | 66% | 82.8% | 86.6% | 47% | 88.4% |
| Energiewende | 79.0% | 72% | 79.9% | 87.9% | 85% | 89.2% |
| Honigbiene | 84.3% | 91% | 85.9% | 90.6% | 72% | 93.1% |

(The capped trims lose 9–18% of the texts' importance.)

**Readout.** Cutting alone can't reach 98%: unknown words are spread
evenly (§10), so it would take half to nine tenths of the text. A capped
cut buys **+0.9 to +2.5 points**, which makes it a *last-mile* tool, not a
main lever: it finishes a text that's already close (Rumpelstilzchen
97.1% → 98.1% with 13% of the words cut), and it's worth about as much as
compression is now, more selectively.

Proposed (not built): `trim_to_target`, after the edits, off by default.
Drop only what's needed to reach the target, never more than a cap
(words and importance), never the first sentence or a sentence another
one refers to (compression's reference guard), never in stories, and
mark cuts in the output so the reader can expand them. Prefer list-like
sentences (no finite verb: board-member lines, enumerations) and
parentheticals, which carry many names and terms and little of the
argument. Replaces compression's fixed 70% with "cut what's needed".

The numerator side still has room the denominator doesn't: cognate
synonyms as swap targets (§25), the gate gaps (§23), and better candidate
supply (§27).

## 27. Are we using the small models well? An audit (2026-12-13)

Maintainer's question: have we squeezed everything out of Apple's
on-device model (and Qwen)? **No.** What we did follows the basics:
instructions separate from the prompt, structured output (`@Generable`
with `@Guide` descriptions; JSON schemas for Ollama), a fresh session per
request, greedy decoding for one answer and seeded sampling for several,
number masking, keep-words, neighbour sentences as context, and every
answer through the deterministic gates. What we didn't, most promising
first (all to be measured with `make benchmark` plus a reading):

1. **Ask for a choice, not a composition.** Small models are much better
   at classifying and selecting than at writing German. Give the model the
   sentence, the hard word and the candidates our statistics already
   vetted (known synonyms, cognates, compound heads, inflected by our morph
   table) and have it *pick one or none*, constrained by the output schema
   (FoundationModels: a dynamic schema with `anyOf` choices; Ollama: a JSON
   schema `enum`). Its job shrinks to "which fits this sentence", the place
   our checks are weakest (sense in context: *Rad* → *Fahrrad*). §20's
   yes/no judge (69%) is a weaker version of this: one candidate at a time,
   no comparison.
2. **Order the output fields so the model plans before it writes.**
   Guided generation fills properties in declaration order; `Rewrite`
   declares `sentence` before `replacements`, so the model writes the
   sentence and then describes it. Replacements first, then the sentence
   that applies them.
3. **Few-shot examples.** No prompt carries a worked example. Two or three
   short ones (a hard sentence, the replacements, the result) in the
   instructions are the standard lever for small models.
4. **Decode as the model card says.** Qwen3 recommends temperature 0.7,
   top-p 0.8, top-k 20 in non-thinking mode and advises against greedy
   decoding; we used greedy, then temperature 0.8 with Ollama's default
   top-p/top-k. Q4 quantization also costs quality, most in languages
   other than English; Q8 fits in 16 GB.
5. **Pick a model for its German, not its size.** Qwen3 was chosen on a
   short faithfulness check; its German grammar is the problem (§24).
   Candidates with stronger German in the same size class: Llama 3.1 8B
   (German officially supported), Gemma 3 (broadly multilingual),
   EuroLLM 9B and Teuken 7B (trained on European languages), Mistral. Same
   harness, same gates, one run each.
6. **Guardrails and errors.** Two of Apple's calls failed in §19.
   FoundationModels has a less restrictive guardrail setting meant for
   transforming the user's own content (to verify on our macOS version);
   failures should be logged by type (guardrail, context size) rather than
   counted as one number.
7. **Session hygiene and speed.** Prewarm the session; reuse one session
   per article if article context helps (watch the 4,096-token window).
8. **An adapter (long term).** Apple's adapter training toolkit fine-tunes
   the on-device model with LoRA. Reviewed cloud rewrites (§17–18) are the
   training data; the cost is that an adapter must be retrained for each
   OS model update. This is the route that could change the on-device
   ceiling, not prompt tweaks.

Items 1–4 are cheap and independent: one PR each, benchmarked before and
after.

## 28–32. Not in this notebook

This work was done before the public release (2026-12-14, see
`CHANGELOG.md`) and its write-ups were not carried over. Code comments still
cite it: §29 gate fixes and cognate swaps, §30 the model chooser, §31 trim to
target, §32 the gold set.

## 33. Statistics stage: measured before changing the gates (2026-12-23)

Plan: `docs/plans/statistics-leapfrog.md` (PR #1), steps WP0, WP1 (the
stemmer only) and the WP10 count. Six lab texts, the maintainer's reader
(LingQ level 3+), default `Params`, `scripts/lab.py`. Labels are Claude's,
from reading every sentence; not yet reviewed by the maintainer. Analysis:
`scripts/gate_report.py`; gender count: `scripts/probe_gender.py`.

**WP0: every gate logged, no output change.** `log_all_gates=true` runs all
gates on every attempt and stores each verdict in `Attempt.gates`; the
first failing gate in the usual order still decides. Edits, attempt logs,
lemma outcomes and edit reports were identical to the default run on all
six texts. 373 attempts, 52 accepted, 321 rejected. 249 of the 321 fail two
or more enabled gates; only 72 fail exactly one (`meaning_span` 37,
`dict_sense` 27, `ngram` 4, `collocation` 3, `meaning` 1). So turning off
any one gate frees at most a few dozen attempts.

**The current edits (52: 28 delete, 18 synonym, 4 head, 2 cognate).**

| Kind | Good | Wrong | Borderline |
|---|---|---|---|
| synonym | 15 | 2 | 1 |
| delete | 15 | 10 | 3 |
| head | 3 | 0 | 1 |
| cognate | 1 | 0 | 1 |
| all | 34 (65%) | 12 | 6 |

Deletions are the weak spot: 6 of the 10 wrong ones are on Kafka
(*ungeheueren Ungeziefer* → *Ungeziefer*, *faulen Sohnes*, *anstrengenden
Beruf*, a broken *im Vergleich zu seinem Umfang Beine*); the others drop a
fact (*jahrzehntelang*, *bewaffneten*, *verlängerten Hinterleib*) or break
the German (*Auswahl Stämme*).

**Rejected attempts, stratified sample (56 of 321).**

| First-failing gate | Rejected | Sampled | Good swaps in sample |
|---|---|---|---|
| dict_sense | 229 | 15 | 2 |
| meaning_span | 46 | 15 | 4 |
| meaning | 35 | 15 | 4 |
| ngram | 7 | 7 | 1 |
| collocation | 3 | 3 | 3 |
| cognate_unconfirmed | 1 | 1 | 0 |

14 of 56 sampled (25%) were good swaps; weighted by each gate's share of
rejections, about 56 of 321 (17%). Above the plan's 1-in-10 stop rule, so
gate work isn't dropped outright, but see the gate-off runs.

**One gate off at a time** (all with `log_all_gates`, against the logged
default run; mean core-coverage gain per text, default +1.02 points):

| Switch off | New edits | Good / wrong / borderline | Edits gone | Gain |
|---|---|---|---|---|
| `dict_check` | 22 | 10 / 10 / 2 | 7 (4 good, 3 wrong) | +1.38 |
| `ngram_check` | 4 | 0 / 4 / 0 | 0 | +1.10 |
| `collocation_check` | 3 | 3 / 0 / 0 | 1 (good, replaced by a swap) | — |
| `keep_meaning_adverbs` | 5 new deletions | 0 / 5 / 0 (*vorher* ×2, *fortan*, *insofern*, *langfristig*) | — | — |

The n-gram check and the adverb guard are right every time here. The
dictionary check is half right: off, it adds *grenzüberschreitend →
international*, *stilllegen → schließen*, *vorher → früher*, and as many
wrong ones (*Gattung → Art*, *erzeugen → schaffen*, *Zusammenbruch →
Einbruch*, *ungeheuer → tief*). The collocation check rejected 3 good swaps
and nothing else, on 3 cases.

**WP1: the English stem (`en_stem_fix`).** The legacy stem cut a final *e*
only with a suffix (*merge* / *merg-ed*) and kept doubled consonants
(*stopp-ed*). Fixed, on both sides. On the six texts: one edit fewer, the
wrong *steigern → verbessern* (gold sw-16), now rejected because the sense
check finds "increased" in the sentence; no new edits. `span_near` found
the right chunk in 3 more attempts, all wrong swaps still caught by the
dictionary check. The plan's motivating cases are not stem misses: *ferner*
→ *zudem* fails on an inserted "also" with no gloss of *ferner* in the
English, and *zusammenlegen → verbinden* is a real sense mismatch. Off by
default until benchmarked.

**Benchmarked (2026-12-25),** standard suite, off then on (`benchmark.py
--set`, runs `2026-12-25-194715-f1a3be5` and `-200109-f1a3be5`). Counting and
the gold set (24/42 wrong caught, 58/60 good passed) are the same; the gold
gates don't read the switch. Statistics, mean core coverage: B1 89.88% both
(36 edits both), maintainer 86.30% → 86.27% (45 → 44 edits, only the wrong
*steigern → verbessern* gone). On device: Deutsche Bahn 84.08% both,
Energiewende 80.65% → 80.52%. Times 833 s and 832 s. It was still off for these two runs.

**Default on (2026-12-25),** the maintainer's decision. `pipeline.LEGACY`
keeps the old stem, so it still reproduces the frozen baselines. Fast tests
71 OK (2 skipped), slow tests 4 OK. Run `2026-12-25-202954-a2c995a` with the
new default is identical to the "on" run in counting, statistics edit logs,
on-device results and gold set.

**WP10: gender (count only).** 139 candidate occurrences across 58 lemmas
were dropped for gender. With the article, determiners and attributive
adjective endings rewritten to the new gender (probe only, not in the
pipeline), 118 could be rewritten and 2 passed every gate (*Abbildungen →
Bilder*, *Energiekosten → Kosten*), of which 1 lemma (1 token) wasn't
already edited another way. The rewrites read as correct German; the
candidates fail because they mean something else (*Druck → Kompression*,
*Schuld → Grund*): `dict_sense` fails 100 of 118.

**What it means.** The stage's problem is precision before recall: 12 of
52 current edits are wrong, most of them deletions, while the best recall
lever (dictionary check off) buys +0.36 points at half wrong. Gender
rewriting is worth 1 token. Next: tighten deletions (Kafka first), and
replace the dictionary check only with a sense signal that beats it on
these labels; don't build WP10.

## 34. Deletion guards (2026-12-23)

**Correction to §33:** 6 of the 10 wrong deletions were on Kafka, not 7.

**Why wrong deletions got through.** A deletion is checked only by the
sentence-level meaning test at the lenient thresholds (chrF ≥ 45, cos ≥
0.80) and LanguageTool: no word-level span check (`span_cos` is `None` for
deletions) and no n-gram check. Dropping one modifier barely moves sentence
scores, so wrong deletions scored as high as good ones (*faulen Sohnes*
95.8 / 0.981, *bewaffneten Angehörigen* 96.3 / 0.987); no threshold
separates them. By mechanism, the 10 wrong ones of §33:

- broke the German: *Auswahl geeigneter Stämme* → *Auswahl Stämme*
  (agreement.py flags it, but it ran only on model swaps), and *im
  Vergleich zu seinem Umfang kläglich dünnen Beine* → *… Umfang Beine*
  (spaCy attached the extended attribute to *vielen*, so the "adjective has
  dependents" rule didn't see it);
- removed a phrase's completion or a fact the existing lists missed:
  *von der Höhe herab* (directional), *jahrzehntelang* (duration), the
  focus of *was für einen anstrengenden Beruf!*, the manner adverbial
  *hilflos*;
- removed content no surface rule sees: *ungeheueren Ungeziefer*, *faulen
  Sohnes*, *vier bewaffneten Angehörigen*, *verlängerten Hinterleib*.

**Fix** (`delete_guards`, default on; `false` restores the old candidates
and gate chain exactly, checked: identical edit logs on six texts). Never
delete an adverbial adjective (ADJD; in practice no ADJD deletions, which
on §33's labels were 0 good, 1 borderline, 2 wrong), a directional adverb,
a duration adverb, the focus of *was für (ein)*, or an adjective after a
noun inside its own noun phrase (a split extended attribute); run the
agreement check on deletions. A rule for adjectives after numbers was
tried and dropped in review (*zwei große Häuser* → *zwei Häuser* is fine).

**Result** (six texts, maintainer, labels from §33):

| | Edits | Deletions good / wrong / borderline | All good / wrong / borderline | Mean gain |
|---|---|---|---|---|
| Before | 52 | 15 / 10 / 3 | 34 / 12 / 6 | +1.02 |
| Guards | 45 | 15 / 4 / 2 | 34 / 6 / 5 | +0.87 |
| No deletions on fiction | 41 | 13 / 4 / 0 | 32 / 6 / 3 | +0.80 |
| Guards + no deletions on fiction | 39 | 13 / 2 / 0 | 32 / 4 / 3 | +0.76 |

The guards drop 6 wrong deletions and 1 borderline, keep all 15 good ones,
and cost 0.15 points on average (Kafka 1.67 → 1.01, Berliner Mauer −0.13,
Honigbiene −0.13). Switching deletions off for fiction as well removes
Kafka's last 2 wrong deletions but also its 2 good and 2 borderline ones,
for −0.64 points on Kafka; not done. The simulated B1 reader on the same
texts: the guards block 7 deletions, 6 wrong and 1 borderline, none good
(same texts, so not an independent check). Left: 4 wrong deletions that
need a check of what a modifier contributes, not a word list.

## 35. Banning the hard words on the way back (2026-12-26)

**Idea.** In the round trip, suppress each sentence's uncovered words in the
en→de step (`round_trip_ban`, CTranslate2 `suppress_sequences`, the word as
written and capitalised). Off by default. One suppress list per call, so each
sentence gets its own call. **The code, the setting and the two run files stay
on branch `experiment/round-trip-ban`; none of it is on `main`.**

**Controls.** Per-sentence calls with nothing banned give the same candidates
as the one batch (94 of 94 sentences). With each sentence's longest word
banned, candidates containing it: 313 without the ban, 0 with it.

**Result** (standard suite, maintainer, runs `2026-12-26-013141-33b8229` off
and `-014700-33b8229` on). The off run matches `main`.

| Core coverage after round trip | off | on |
|---|---|---|
| Deutsche Bahn | 84.08%, 13 sentences | 83.25%, 10 sentences |
| Energiewende | 80.52%, 2 sentences | 80.10%, 0 sentences |

Round-trip time: 80 → 138 s and 36 → 95 s. Of the 7 new Deutsche Bahn
sentences 3 are good, 1 borderline, 3 wrong (read by Claude). *stillgelegt*
came back as *still gelegt*: the model spells around the ban, and the two
pieces count as known words.

**Why it loses.** More candidates fail the gates, anchoring most (Deutsche
Bahn 56 → 103 rejections, Energiewende 101 → 212): forced to avoid a noun,
the model picks one with no anchor in the source. Not tried: banning one word
at a time, or lemmas and inflections. The bar (+1 point on either article, at
most 1 in 10 new sentences wrong) is missed; don't turn it on.

## 36. Pre-teaching on full-length texts (2026-12-26)

Counting only, no edits: the full raw downloads of the six lab texts, filtered
as `prepare_texts.py` does but not trimmed (each excerpt is the start of its
full text, checked). Words ranked as `pipeline.preteach` ranks them (most
still-uncovered occurrences first). Maintainer's vocabulary. Points of core
coverage added, excerpt → full text. The script is a throwaway, not in the
repository.

| Text | Words (full) | +10 words | +25 words | Words to 98% (full) |
|---|---|---|---|---|
| Kafka | 19,240 | 2.1 → 0.6 | 4.0 → 1.2 | 946 |
| Rumpelstilzchen | 978 | 1.3 → 1.2 | 2.9 → 2.8 | 10 |
| Berliner Mauer | 15,620 | 2.0 → 0.8 | 4.2 → 1.4 | 1,162 |
| Deutsche Bahn | 4,938 | 2.7 → 1.1 | 5.2 → 2.1 | 502 |
| Energiewende | 11,207 | 4.6 → 1.4 | 6.5 → 2.4 | 974 |
| Honigbiene | 7,534 | 2.9 → 0.9 | 5.1 → 1.6 | 637 |

A simulated B1 reader shows the same shape (+10 on the five long texts: 0.7
to 1.3; words to 98%: 286 to 919).

These use `gloss_once_nouns` (default): a repeated unknown noun already counts
as covered after its first time, so teaching it buys one token. With the rule
off, 10 words add 0.7 to 3.5 points on the five long full texts and 2.5 to 8.1
on their excerpts.

**What it means.** The 1–4 points measured on excerpts don't carry over to
whole articles and stories. Pre-teaching one text's top 10 or 25 words is a
small lever there.

## 37. Lumo as the meaning check (2026-12-26)

Measurement only; nothing changed. Proton's Lumo (cloud, through a local
proxy) saw one before/after sentence pair per request, no labels, one fixed
prompt ("GOOD only if the meaning is the same and the German is correct"),
each set twice. **The labels are Claude's, not reviewed by the maintainer.**

| Set | Good let through | Wrong let through | Borderline let through |
|---|---|---|---|
| The 22 swaps the dictionary check blocks (§33, check off) | 6 and 8 of 10 | 3 and 3 of 10 | 0 of 2 |
| 55 other rejected swap attempts | 10 and 13 of 14 | 0 and 0 of 33 | 2 and 3 of 8 |

Verdicts that differed between the two runs: 2 of 22 and 4 of 55. The same
three wrong swaps passed both times on the first set (*darstellen → zeigen*
twice, *ferner → zugleich*). The dictionary check blocks all 22; replacing it
with Lumo would let back 9 to 11 swaps, 3 of them wrong. Not good enough on
this evidence, and it would leave the device. Per-item verdicts are kept
locally (`data/labels/judge-lumo-2026-12-26.json`, git-ignored).

## 38. Cheaper meaning signals (reported, not verified)

Word vectors, thesaurus overlap and sentence context were tried as signals in
place of the dictionary check, and **none beat it**. Reported by an earlier
cloud session; no numbers, run files or scripts were found on the maintainer's
Mac or in this repository, so it has not been verified. Measure again before
relying on it.

## 39. A repeatable benchmark for local models (2026-12-27)

The code this section names (`scripts/model_bench.py`, the Ollama round-trip
generator, `extra_checks.py`) is on branch `experiment/translator-round-trip`
only; `main` has the run files, the verdicts and these results.

**Why.** Each model trial so far was run by hand, with different inputs.
`scripts/model_bench.py` runs any Ollama model (or Apple's) the same way, on
top of the default pipeline's output (`--input original` for the raw text).

```
.venv/bin/python scripts/model_bench.py run --model ollama:<name> [--texts ...]   # LanguageTool on :8081
.venv/bin/python scripts/model_bench.py judge <run>                  # lists changes not judged before
.venv/bin/python scripts/model_bench.py judge <run> --import <file> --by "<who>"
.venv/bin/python scripts/model_bench.py report                       # docs/models.md
```

Proposals are collected with only the model loaded; the model is then
unloaded and every variant (samples, sentence or replacements, extra checks)
is checked from the same proposals. `benchmarks/models/*.json` holds numbers
and ids only; verdicts are kept by id in `benchmarks/model-judgements.json`,
so a change is read once. The number to compare is **core_good**: coverage
with only the changes read as good.

**Not covered yet:** the chooser mode (§30, `lab.py --choose`) and a
one-word proposal mode for Ollama models. The `form` check
(`extra_checks.py`) was written from MiniCPM5's errors; it flagged none of
the 110 gold pairs' wrong changes, so treat its score on that model as
optimistic. The `sense` check caught 10 of the 18 wrong gold changes the
current gates miss and rejected 16 good ones: not usable as a gate.

On this 16 GB Mac a 10 GB model leaves single-digit free memory even without
the checking models.

**First comparison (2026-12-27),** MiniCPM5 15B on top of the defaults, run
`2026-12-27-144449-27e2a7f`, labels by Claude, unreviewed. core_good /
wrong changes, out of all changes:

| Variant | Kafka (defaults 87.77%) | Deutsche Bahn (defaults 84.08%) |
|---|---|---|
| base | 89.00%, 5 of 15 | 84.76%, 7 of 16 |
| form check | 89.00%, 3 of 13 | 84.76%, 7 of 16 |
| replacements only | 88.39%, 4 of 10 | 84.73%, 2 of 9 |
| first answer only | 88.75%, 3 of 10 | 84.50%, 4 of 9 |
| form + sense | 88.75%, 2 of 8 | 84.47%, 2 of 7 |

core_good assumes a checker that keeps exactly the good changes. The model
adds 0.7 to 1.2 points that way; with today's checks about a third of what it
changes is wrong, so nothing changes by default.

**Stricter checks, tested on unseen text (2026-12-27),** run
`2026-12-27-155404-1fe1342`: Berliner Mauer, Energiewende, Honigbiene, which
MiniCPM5 had not been run on. The two strict variants were fixed beforehand
from the Kafka and Deutsche Bahn verdicts (form check plus a higher meaning
threshold). Labels by Claude, unreviewed, read without knowing the variant.

| Variant (three texts) | good | borderline | wrong |
|---|---|---|---|
| base (`entail` 0.5) | 7 | 13 | 26 |
| form, `entail` 0.8 | 7 | 11 | 20 |
| form, `entail` 0.9 | 7 | 9 | 17 |
| replacements only, form, 0.8 | 4 | 8 | 13 |

No good change was lost by the stricter threshold. Still more wrong than good
get through, and the good ones add only 0.1 to 0.5 points per text, so nothing
changes by default. Also tried on the labelled pairs: MiniCPM5 judging its own
changes rejected 17 of 19 good ones (useless), and tighter n-gram thresholds
lost about as many good changes as they caught wrong ones.

**Translation models in the round trip (2026-12-27),** run
`2026-12-27-192308-ff81dcf` (`model_bench.py run --mode roundtrip`,
`local_pipeline.py --generator ollama:<model>`). Both translators gave the
same candidates on a repeat and alone versus in a batch (two sentences).
Core coverage after the round trip; labels by Claude, unreviewed.

| Generator | Kafka | Deutsche Bahn | Time |
|---|---|---|---|
| opus-mt (default) | 87.77% | 84.08% | 2 min |
| TranslateGemma 4B | 87.58% | 82.30% | 14–18 min |
| Index-Translate 2B | 88.29% | 82.45% | 11–12 min |

Counting only the changes read as good (from 87.31% and 81.56% after the
statistics stage):

| Generator | Kafka | Deutsche Bahn | good / borderline / wrong |
|---|---|---|---|
| opus-mt (default) | 87.31% | 83.56% | 10 / 4 / 2 |
| TranslateGemma 4B | 87.58% | 81.94% | 3 / 1 / 1 |
| Index-Translate 2B | 87.47% | 82.37% | 6 / 4 / 3 |

Neither is better overall; opus-mt stays. The same day, Gemma 4 E4B as a
rewriter on top of the defaults did worse than MiniCPM5 (core_good 88.38% and
84.39% against 89.00% and 84.76%; 17 wrong of 29).

## 40. Is there a newer Opus-MT for German and English? (2026-12-27)

A look at the Hugging Face model pages, no benchmark. The weights in use
(`Helsinki-NLP/opus-mt-de-en`, `opus-mt-en-de`) date from February 2020.

| Model | Released | Compared with the one in use |
|---|---|---|
| `opus-mt_tiny_deu-eng`, `opus-mt_tiny_eng-deu` | March 2026 | smaller, distilled; about 3 points lower on a standard translation test (as published) |
| `opus-mt-tc-bible-big-deu_eng_fra_por_spa-mul` | May 2024 | over a thousand target languages; a poor fit for one pair |

No direct successor was found. The model list loaded was cut off, so a newer
German–English release may have been missed. Opus-MT stays; the tiny models
would matter only where speed or size does (a phone).

## 41. The plan's untested ideas, benchmarked (2026-12-27)

Plan: `docs/plans/statistics-leapfrog.md` (PR #1). Code on branch
`experiment/plan-ideas` only; every new behaviour is a switch that is off,
and no default changed. Six lab texts, the maintainer's reader (level 3+),
the statistics stage. Harness: `scripts/idea_bench.py`; verdicts by change id
in `benchmarks/idea-judgements.json`. Labels are Claude's, unreviewed.
The scripts and number files named in this section are on that branch, not on
`main`.

Left out: WP0, the stem fix, deletion guards, WP10 (measured, §33–34);
hypernyms, gloss embeddings, frequency swaps, cognates, sentence trimming,
single-text pre-teaching (§9–31, §36); and the stricter meaning check (§39),
kept for later.

### Results

Points of core coverage over the current defaults (mean of six texts),
counting only changes read as good. Defaults: 86.08% on that count, 44
edits, 34 good / 5 borderline / 5 wrong. New = changes the defaults don't
make. Numbers: `benchmarks/ideas/2026-12-28.jsonl`.

| Idea | Switch | Gain | New good / borderline / wrong | Good edits lost |
|---|---|---|---|---|
| **Learned acceptance score** (WP3) | `acceptance_model` | **+0.22** | 13 / 3 / 3 | 3 |
| Word-level translation (WP5) | `extra_sources=pivot` | +0.06 | 4 / 2 / 4 | 0 |
| Smoothed collocation score (WP1) | `collocation_measure=pmi` | +0.05 | 3 / 0 / 0 | 1 |
| Corpus-vector sense signal (WP1, WP4) | `sense_vectors` | +0.05 | 4 / 0 / 9 | 2 |
| Odenet synonyms (WP2) | `extra_sources=odenet` | +0.04 | 3 / 0 / 0 | 0 |
| Inverted WikDict (WP2) | `extra_sources=invdict` | +0.04 | 3 / 1 / 8 | 1 |
| Inserted article or "also" ignored (WP1) | `span_ignore_fillers` | +0.03 | 1 / 0 / 0 | 0 |
| Distributional thesaurus (WP4) | `extra_sources=distrib` | +0.03 | 4 / 2 / 6 | 2 |
| Morphological relatives (WP2) | `extra_sources=morph` | 0 | none | 0 |
| Compound recombination (WP2) | `extra_sources=compound` | 0 | none | 0 |
| Rank candidates by n-gram (WP1) | `candidate_order=ngram` | 0 | 2 / 0 / 0 | 2 |
| n-gram threshold −2.0 (WP1) | `ngram_min_delta` | 0 | 0 / 0 / 1 | 0 |
| n-gram threshold −0.5 (WP1) | `ngram_min_delta` | −0.05 | none | 2 |
| n-gram fill-in (WP4) | `extra_sources=ngramfill` | −0.05 | 1 / 3 / 2 | 3 |
| Clause-level cuts (WP7) | `clause_trim` | 0 | 0 / 6 / 10 | 0 |

Two combinations of the above (not the learned score):

| Combination | Gain | All edits good / borderline / wrong |
|---|---|---|
| Odenet + fillers + PMI + n-gram ranking | +0.12 | 40 / 5 / 4 |
| the same + word-level translation | +0.12 | 40 / 6 / 8 |

**Reading.**

- **The learned score is the one idea worth carrying on.** It replaces the
  dictionary, span, n-gram and collocation gates with one logistic score on
  the same features (sentence meaning, grammar and agreement checks stay).
  All edits: 44 good / 8 borderline / 7 wrong, against 34 / 5 / 5, with a
  gain on five of six texts (the sixth has no edits either way).
- **The clean small fixes stack** to +0.12 with one wrong change fewer than
  the defaults: Odenet, the filler rule, the PMI collocation score and n-gram
  ranking.
- **New sources mostly feed the dictionary gate rejections.** Accepted /
  attempted: Odenet 3 / 133, inverted WikDict 12 / 199, word-level
  translation 10 / 901, distributional 12 / 2,777, fill-in 6 / 3,057,
  morphology 0 / 12, compound 0 / 0. The corpus sources are also slow (six
  texts took 40 minutes for the distributional one).
- **Clause cuts should stay off.** Not one of 16 new cuts read as good: they
  drop roles, reasons and story detail.
- **Against the current defaults none of this closes the gap:** the best is
  +0.22 points, with texts 1 to 18 points short of 98%.

**The learned score, as measured.** One model per text, trained on the other
five (`scripts/train_acceptance.py`), 296 labelled attempts, threshold at
75% precision on the training texts. On the labelled attempts it keeps 36
good and 14 wrong where the hand gates keep 27 and 19. Caveats: every label
is one reading by Claude, unreviewed, by the reader of its own output; the
texts are the same six everything was tuned on (only the weights are held
out); features and threshold rule were set once and not tuned, but not on an
untouched set either. The plan asks for held-out texts before trusting it.

**Limits of all rows.** Six texts, one reader; differences of a few
hundredths of a point are one or two words. Variants were run once each.
The new sources were checked for repeatability only on small inputs (the
translation alternatives twice on one sentence, the word vectors on a toy
corpus), not alone against batched on the lab texts.

Not merged and not switched on. The stricter meaning check is still to do.

### Pre-teaching by use in other texts (WP8)

`scripts/preteach_heldout.py`: choose the words from the *other five* texts.
Points of core coverage, mean of six texts (counts from run
`2026-12-26-014700-33b8229`):

| Words | the text's own list | other texts, by tokens | other texts, by number of texts |
|---|---|---|---|
| 5 | 1.71 | 0.14 | 0.18 |
| 10 | 2.52 | 0.23 | 0.21 |
| 25 | 4.58 | 0.26 | 0.33 |

Between unrelated texts a shared list is worth about a tenth of the text's
own. §13's shared list (1.1–3.5 points) was chosen with the target text in
the pool. A pool from one topic or series is untested.

Edit order by expected use was not run: edits don't compete. The 15% cap on
changed words never binds (at most 2.1%, plan §2.1), so order matters only
for a text near the target.

### Reader probability model (WP6)

`scripts/reader_model.py`: logistic regression on frequency, length, cognate,
suffix, word family and compound head, five-fold over 9,214 saved lemmas
(3,705 known at level 3+).

| Held-out AUC | |
|---|---|
| model | 0.708 |
| frequency alone | 0.635 |
| current counting rules (yes/no) | 0.626 |

It is well calibrated (predicted and observed within 0.09) but rarely sure:
420 words reach P ≥ 0.8 (83% of them known), 9 reach 0.9. Expected coverage
on the six texts reads 1.2 to 7.7 points above core coverage, mostly from
many unknown words at P 0.2–0.6. **That is a different count, not a gain:**
no text changes. The fit and the test use only words the reader has saved;
the texts' unknown words are largely never saved, where nothing here says the
probabilities hold. Using it as the metric is the maintainer's decision
(plan §7), and it needs unseen words marked by hand first.

### Mined multi-word patterns (WP7, second half)

`scripts/lvc_ceiling.py`: light-verb constructions (*in Betrieb nehmen*) in
the six texts. 18 attested, 5 unknown tokens inside them: **0.11 points at
most**, before finding any replacement. Not built.
