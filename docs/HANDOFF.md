# Handoff

Snapshot of where things stand. Overwrite it at the end of a session; the
history lives in `CHANGELOG.md` and `design.md`. Every output-changing
choice, its switch and its measured cost: `tradeoffs.md`.

*As of 2026-12-27.*

## State

- **Statistics stage** (`scripts/lab.py`, `pipeline.py`): core coverage +0.5
  to +2 points per text (§14–16, §25). Maintainer, six texts: 44 edits, 34
  good / 5 wrong / 5 borderline (Claude's labels). Deletion guards (§34) and
  `en_stem_fix` are on by default.
- **Counting:** cognates are recognised by normalised spelling and confirmed
  in context (§25); the old rule is one switch away.
- **On-device stack** (`scripts/local_pipeline.py`): Deutsche Bahn 81.3% →
  84.1% (10 of 13 sentences good), Energiewende 79.0% → 80.5% (2 of 2),
  maintainer (`benchmarks/runs/2026-12-25-202954-a2c995a.json`).
- **Model paths:** Apple's 3B and Qwen3 8B both added little under the gates
  and made many German errors (§19–21, §24). Only a cloud model (Haiku) got
  near 98% (§17–18).
- **Local models, 2026-12-27 (§39, §40):** MiniCPM5 and Gemma 4 as rewriters
  and two translators in the round trip changed no default. A stricter meaning
  threshold plus a form check removed wrong rewrites without losing good ones
  on unseen text; not yet tried on the round trip. Harness on
  `experiment/translator-round-trip`.
- **Tried and not adopted:** banning hard words in the round trip (§35, code
  on `experiment/round-trip-ban`); Lumo as the meaning check (§37); cheaper
  meaning signals (§38, unverified). Pre-teaching buys little on full texts
  (§36).

## Next

0. **Statistics:** deletions still hold wrong edits; a sense signal for the
   dictionary check only if it beats the current one on §33's labels.

### Plan ideas

All benchmarked 2026-12-28 on `experiment/plan-ideas` (design.md §41), none
switched on. Open: held-out texts and a maintainer review of the labels, then
decide on the learned score; the stricter meaning check (§39); whether
expected coverage is a metric (§41, plan §7).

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
