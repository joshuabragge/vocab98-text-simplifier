# Trade-off ledger

Every choice that changes the final text or the coverage number, in one
place: the default, the switch that undoes it, what it measurably does, and
when to revisit it. This is for deciding what ships and for re-tuning when a
better component arrives (a comprehension model, a stronger generator, a
grammar checker on device). Evidence is in `design.md` (§ numbers).

To measure a change to the counting rules: `scripts/compare_settings.py`
(seconds; lists every word whose status changed). To measure a change to
the edits: `scripts/lab.py --set …` on all six texts, then read the changed
edits. To measure the round trip: `scripts/local_pipeline.py` and diff
`accepted.json`. "Good on reading" always means someone read every change.

Columns: **Default** · **Off / alternative** (the switch) · **Impact when
on** (measured) · **Revisit when**.

## 1. What the percentage counts

| Choice | Default | Off / alternative | Impact when on | Revisit when |
|---|---|---|---|---|
| Rare nouns, adjectives, adverbs leave the count, like names (§10, §14) | on, Zipf < 3 | `exclude_terms=false`, `term_max_zipf` | +0.3 to +6.4 pts core | A comprehension model gives rare words a real probability |
| …only if the reader knows the compound's head (§15) | on | `terms_need_known_head=false` | Removed 43 debatable set-asides on DB | same |
| Acronyms leave the count (§14) | on | `exclude_acronyms=false` | small | — |
| Cognates count as known (§14, §25) | on, normalised spelling + confirmed in context | `cognates_known=false`; `cognate_match=raw`, `cognate_context=false`, `cognate_min_len=5` (= the §14 rule) | vs the §14 rule, six texts (maintainer): +16 words recognised, all correct (*spinnen* ×7, *Konflikt*, *Fotografie*, *Honig* …); 7 dropped (4 false friends or junk: *Wende*, *Novelle*, *Sicht*, *Jucken*; 3 conservative: *insofern*, *Fusion*, *flimmern*). Core −0.4 to +1.0 pts per text; full coverage unchanged. Statistics: *stoppen* → *halten* (wrong) no longer made. Cost: one cached translation per sentence with a candidate | Native languages other than English; a better translator (a true cognate the translator paraphrases or drops goes unconfirmed: *Basis*) |
| Word families count as known (§13–14) | on | `word_families_known=false` | +0 to +2 pts | — |
| Very common words count as known (§14–15) | Zipf ≥ 5.0 in news *and* general German | `known_zipf_floor=0`, `floor_needs_general=false` | Stand-in for ability; the maintainer knows 96% of saved Zipf ≥ 5.5 words | Comprehension model's ability term replaces it |
| A repeated unknown noun is glossed once, then counts as covered (§10–11) | on | `gloss_once_nouns=false` | +0.1 to +8.9 pts | Glossing UI changes |
| Level counted known (§9) | LingQ 3+ | `--known-min-level 4` or `5` | Level 3 is the maintainer's judgement | Per-reader calibration |

## 2. Which words stay unknown (the learning budget)

| Choice | Default | Off / alternative | Impact when on | Revisit when |
|---|---|---|---|---|
| Keep the most learnable unknown words, up to 2% (§16) | `protect_mode=value`, value ≥ 4 | `protect_mode=legacy` | Coverage 0 to −1 pt (the 2% kept on purpose); words left unknown are more worth learning | Reader preferences ("fewer glosses") |
| Edit the least learnable words first (§16) | `edit_order=value` | `edit_order=count` | Mean value of edited words 5.96 → 5.24 (Energiewende) | — |
| Learning-value weights | invented | `value_w_*`, `value_rare_penalty` | Untested beyond the six texts | A learner study, or the comprehension model |

## 3. Statistical edits

| Choice | Default | Off / alternative | Impact when on | Revisit when |
|---|---|---|---|---|
| Delete optional modifiers (§9–10) | on | `delete=false` | About half the edits (6 of 13 on Energiewende, maintainer) | — |
| Never delete restrictive adjectives (§15) | on (list + suffixes + corpus pairs) | code (`RESTRICTIVE_*`) | Stopped fact changes (*stellvertretende Vorsitzende* → *Vorsitzende*) | — |
| Never delete time, logic, frequency, negation adverbs (§25) | on (`MEANING_ADVERBS`) | `keep_meaning_adverbs=false` | Blocked 7 deletions in 12 runs, all meaning losses (*vorher* ×2, *fortan* ×2, *insofern* ×2, *langfristig*); −0.1 to −0.3 pts on 3 runs | A deletion check that reads time and logic, not English cosine |
| Deletion guards (§34) | on | `delete_guards=false` | Six texts, maintainer: wrong deletions 10 → 4, good 15 → 15 (edits 52 → 45); −0.15 pts mean (Kafka −0.66). No ADJD deletions at all | A deletion check that reads what the modifier contributes |
| Synonyms the reader knows (OpenThesaurus), compound heads (§9) | on | `substitute=false`, `compound_heads=false` | ~1 in 7 accepted swaps wrong after the §10 fixes | A context-aware sense model |
| Dictionary sense check (§9, §12) | `dict_match=exact` | `embedding` | `embedding`: +0–0.4 pts, 4 wrong of 11 new swaps | — |
| Collocation and trigram fit (§9, §13) | on, `ngram_min_delta=−1.0` | `collocation_check=false`, `ngram_check=false` | Trigram: ~15 of 18 rejections right | A neural LM on device |
| English stem in the span and sense checks (§33) | on (since 2026-12-25) | `en_stem_fix=false` | Six texts, maintainer: 45 → 44 edits, the one removed is the wrong *steigern → verbessern* (gold sw-16); no new edits; −0.02 pts statistics mean, Energiewende on device 80.65% → 80.52%; B1, gold set and Deutsche Bahn unchanged | A sense check that doesn't depend on English stems |
| Log every gate's verdict (§33) | off | `log_all_gates=true` | None on output: edits, attempts and outcomes identical on six texts; one LanguageTool call per attempt | — |
| Broader nouns from Odenet (§13) | off | `hypernyms=true` | 6 of 7 accepted swaps wrong | — |
| Frequency swaps (§11) | off | `frequency_swaps=true` | 4 of 5 good; no coverage change by design | Comprehension model (`understand_score`) |
| Swap to words the reader is learning (§2 D2) | off | `learning_swaps=true` | untested at scale | — |
| Model-proposed words (§21) | off | `lab.py --llm apple` | No gain (1 good of 6 accepted) | A better on-device model |
| Compression before replacing (§10–11) | off; never for stories | `compress=true` | 30–40% fewer glosses on Wikipedia; breaks stories | Summary mode as a product feature |
| Cognate synonyms as swap targets (§29) | `cognate_swaps=nouns` | `all`, `off` | Nouns: 3 of 3 accepted swaps good; verbs, adjectives, adverbs: 0 of 5 | More labelled swaps |
| Trim sentences to the target (§26) | off | `trim_to_target=true` | Built, list-like sentences only (`trim_only_lists`), at most 15% of words. The §26 ceiling (+0.9 to +2.5 pts, 9–18% of importance lost) had no such limit; no run with it is recorded here | As a last-mile finisher after the edits |

## 4. The round trip (on-device paraphrase)

| Choice | Default | Off / alternative | Impact when on | Revisit when |
|---|---|---|---|---|
| Paraphraser precision (§23) | CTranslate2 float32 | `--generator hf` (same output, slower), `ct2-int8` | float32 = PyTorch's output at 1.8× speed. int8: 4× smaller, slower on Apple silicon, batch-dependent output, 6 wrong of 22 vs 1 of 16 | Shipping to iOS (size); a batch-invariant int8 |
| Stop at the first passing candidate (§23) | on | `--exhaustive` | Ties only: 1 of 13–17 sentences differs, both fine | — |
| Paraphrase may not lose a time/logic/negation adverb without an equivalent (§25) | on (same switch, `MEANING_ADVERB_GROUPS`) | `keep_meaning_adverbs=false` | Rejected the one wrong sentence that dropped *fortan* (Energiewende) and nothing good, after adding phrase equivalents (*also* ~ *d. h.*, *zukünftig* ~ *in Zukunft*) | Equivalents missing from the groups show up as lost good sentences: extend the groups |
| Lexical anchoring of added nouns (§23) | on, nouns under Zipf 5 | code (`anchor.py`) | Rejects *Kapital* → *Hauptstadt*, *Nah-* → *Fernverkehr* (new nouns only, see gaps) | — |
| Independent translator for the meaning check (§23) | Apple Translation | code | Blind spots no longer shared with the generator | Off macOS: another MT system |
| NLI entailment both ways (§18, §23) | ≥ 0.5, contradiction < 0.5 | `--entail-min` | Passed some relation changes (see gaps) | A German NLI model that handles paraphrase |
| Rounds | 2 | `--rounds` | Round 2 adds a few sentences | — |
| Review after the round trip | off | `--review` | Text unchanged; 27/29 paragraphs pass | — |

## 5. Model paths (not defaults)

| Path | Result on Deutsche Bahn (§) | Verdict |
|---|---|---|
| Apple on-device model, sentence gates (§20) | 84.4%, ~17/22 good, ~23 min | Gates hold; supply is the limit |
| Qwen3 8B, sentence gates (§24) | 83.7%, ~7/17 good, 34 min | Worse German than Apple's model here |
| Claude Haiku + review loop (§17–18) | 95.3%, 1 problem left | Only path near 98%; cloud |
| Model chooses among vetted candidates, constrained output (§27) | Built (`lab.py --choose`), off | No result recorded in this notebook: measure it |
| MiniCPM5, Gemma 4 E4B rewriting after the defaults (§39) | MiniCPM5 +0.7 to 1.2 pts counting good changes only, Gemma less; about a third or more of changes wrong | Not adopted |
| TranslateGemma, Index-Translate in the round trip (§39) | Neither better than opus-mt overall, several times slower | Not adopted |
| Prompting and decoding best practice: field order, few-shot, Qwen's sampling, Q8 (§27) | Partly done | Redo before comparing models again |
| Models picked for German (Llama 3.1, EuroLLM, Teuken) (§27) | Not run | Model choice matters more than size here |

## 6. Known gate gaps

Each let a wrong sentence through in §23–24. Fixing one changes output, so
each gets its own measurement. Rows marked *fixed* are in the code (§29).

| Gap | Example | Cheapest fix |
|---|---|---|
| *Fixed:* anchoring checked presence, not count | DB Regio (Personen**nah**verkehr) → (Personen**fern**verkehr), the word already in the sentence | Nouns are counted by occurrence |
| *Partly fixed:* non-existent inflected forms pass German sanity | *Anteilige* (re-inflected compounds like *Gesamtbetriebsrate* are now caught) | Check the form against the morph table |
| Verb–preposition valency | *reduziert … in den Stromsektor*; *Steigerung auf* → *um* | Verb/noun + preposition counts from the corpus |
| Relation changes pass NLI (number hedges *fixed*) | *nach* → *laut* (*bis ca. 2030* → *bis 2030* is now rejected) | Ranking prepositions as roles |
| *Fixed:* mood changes passed every gate | *Waren … gehandelt worden* (had been) → *Wären* (counterfactual) | Verb mood is compared before and after |
| Agreement the parser can't see | *Die Reisende gaben … bei*, *ein vom Bund gehörig* | Morph-table agreement for nominalised adjectives and participles |
| Grammar checker is a Java server | 26 s per article, no iOS | Port the rules we use (§23) |

## 7. Measured on a branch, not on `main`

The switches below don't exist on `main`; all are off on their branches.
Labels are Claude's, not reviewed by the maintainer.

| Switch | Branch | Result | § |
|---|---|---|---|
| `acceptance_model` | `experiment/plan-ideas` | +0.22 pts; 44 good / 8 borderline / 7 wrong edits against 34 / 5 / 5. Needs held-out texts | 41 |
| `extra_sources=odenet`, `span_ignore_fillers`, `collocation_measure=pmi`, `candidate_order=ngram` | `experiment/plan-ideas` | Together +0.12 pts, one wrong change fewer | 41 |
| Other `extra_sources`, `sense_vectors`, n-gram thresholds, `clause_trim` | `experiment/plan-ideas` | −0.05 to +0.06 pts each; clause cuts never good | 41 |
| Stricter meaning threshold and form check | `experiment/translator-round-trip` | On model rewrites: fewer wrong changes, no good one lost. Not tried on the round trip | 39 |
| `round_trip_ban` | `experiment/round-trip-ban` | Worse on both articles; don't turn on | 35 |
