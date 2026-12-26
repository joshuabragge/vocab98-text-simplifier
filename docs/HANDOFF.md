# Handoff

Snapshot of where things stand. Overwrite it at the end of a session; the
history lives in `CHANGELOG.md` and `design.md`. Every output-changing
choice, its switch and its measured cost: `tradeoffs.md`.

*As of 2026-12-26.*

## State

- **Statistics measurement (§33, 2026-12-23):** 52 current edits, 34
  good / 12 wrong / 6 borderline; deletions 15 of 28 good. Rejections: ~17%
  were good swaps (weighted). Dictionary check off: +0.36 pts, half wrong.
  Gender rewriting would add 1 token. `en_stem_fix` is benchmarked (one wrong edit fewer,
  no good one lost); now on by default.

- **Banning hard words in the round trip (§35):** tried, worse on both
  articles; `round_trip_ban` stays off.
- **Statistics stage** (`scripts/lab.py`, `pipeline.py`): tuned. Core
  coverage +0.5 to +2 points per text with few errors (§14–16, §25).
- **Counting:** cognates are recognised by normalised spelling and
  confirmed in context (§25); the old rule is one switch away.
- **On-device stack** (`scripts/local_pipeline.py`): statistics →
  round-trip paraphrasing (CTranslate2 float32) with anchoring, an
  independent translation check and the adverb gate. Deutsche Bahn 81.3% →
  84.0%, 11/11 sentences good, ~2 min per article (§23, §25).
- **Model paths:** Apple's 3B and Qwen3 8B both add little under the gates
  and make many German errors (§19–21, §24). Only a cloud model (Haiku) got
  near 98% (§17–18).

## Next

0. **Statistics (§33):** tighten deletions (6 of 10 wrong ones on Kafka; done in §34);
   (`en_stem_fix` done); a sense signal for the dictionary
   check only if it beats the current one on §33's labels. Drop WP10.

Each item is one PR, measured with `make benchmark` (record the run, read
the changes, add the verdicts) and listed in `tradeoffs.md`.

1. **Gate gaps** (`tradeoffs.md` §6), one PR each: noun counts in
   anchoring; inflected forms against the morph table; verb/noun–preposition
   valency; hedges (*ca.*, *rund*) as part of numbers; mood changes.
2. **Model as chooser** (§27 item 1): pick among vetted candidates with
   constrained output, Apple and Ollama.
3. **Model hygiene** (§27 items 2–4): field order, few-shot examples,
   Qwen's recommended sampling, Q8; then models picked for German (item 5).
4. **Trim to target** (§26): a capped last-mile cut after the edits.
5. **Cognate synonyms as swap targets** (§25).
6. **A gold set** across more texts, so thresholds aren't tuned on two
   articles; then add it to the benchmark.
7. Later: a grammar checker that runs on device (§23); a script for the
   cloud path; a comprehension model (`pipeline.understand_score()`); an
   adapter for Apple's model (§27 item 8).

## Open questions for the maintainer

- Private or public repository on GitHub (named `vocab98-text-simplifier`).
- Apply the bare-stem rule (`bare_stem_of`) to thesaurus swaps too? (§21)
