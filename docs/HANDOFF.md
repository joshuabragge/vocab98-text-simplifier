# Handoff

Snapshot of where things stand. Overwrite it at the end of a session; the
history lives in `CHANGELOG.md` and `design.md`. Every output-changing
choice, its switch and its measured cost: `tradeoffs.md`.

*As of 2026-12-28.*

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
- **Plan ideas (§41, code on `experiment/plan-ideas`):** all the unmeasured
  ideas of `docs/plans/statistics-leapfrog.md` (open PR #1, not merged) were
  benchmarked. Best: a learned acceptance score, +0.22 points (44 good / 7
  wrong edits against 34 / 5). Small clean fixes together: +0.12. None is
  switched on. Labels are Claude's, unreviewed.

## Next

The maintainer wanted the untested plan ideas benchmarked before a stricter
meaning check. That is done (§41).

1. **Stricter meaning check:** a higher meaning threshold plus the form
   check, tried on the round trip (§39).
2. **Learned acceptance score (suggested, not decided):** test it on texts
   and a reader it was not tuned on, with the maintainer reviewing the labels
   (§41, plan WP9).
3. **Statistics:** deletions still hold wrong edits; a sense signal for the
   dictionary check only if it beats the current one on §33's labels.
4. **Open gate gaps** (`tradeoffs.md` §6): verb/noun–preposition valency,
   relation changes, inflected forms beyond re-inflected compounds, agreement
   the parser can't see.
5. **Model chooser** (`lab.py --choose`, built): measure it.
6. **Model hygiene left** (§27 items 4–5): Q8 weights, models picked for
   German.
7. **A wider gold set:** 96 of its 110 pairs are from Deutsche Bahn and
   Energiewende.
8. Later: a grammar checker that runs on device (§23); a script for the
   cloud path; a comprehension model (`pipeline.understand_score()`); an
   adapter for Apple's model (§27 item 8).

Each item that changes output is one PR, measured with `make benchmark`
(record the run, read the changes, add the verdicts) and listed in
`tradeoffs.md`.

## Open questions for the maintainer

- Use the reader probability model (§41) as a coverage measure? It needs
  unknown words marked by hand first.
- Restore the §28–§32 write-ups to `design.md` from the private history?
- Apply the bare-stem rule (`bare_stem_of`) to thesaurus swaps too? (§21)
