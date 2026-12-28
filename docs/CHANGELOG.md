# Changelog

Dated log of what landed. Results and their evidence: `design.md`.

## 2026-12-28

Docs only; no code or default changed.

- The statistics plan's untested ideas benchmarked and recorded (§41): a
  learned acceptance score adds 0.22 points and a set of small fixes 0.12;
  the rest add almost nothing and clause cuts are never good. Code on
  `experiment/plan-ideas`.
- README, handoff and trade-off ledger brought up to date: what has been
  tried, the latest benchmark reading (10 of 13 good on Deutsche Bahn), and
  features already built that were still listed as to do.

## 2026-12-27

Results recorded; no code or default changed on `main`.

- Local models as rewriters on top of the defaults (§39): MiniCPM5 adds 0.7 to
  1.2 points counting good changes only, Gemma 4 E4B less; about a third or
  more of their changes are wrong.
- TranslateGemma and Index-Translate in the round trip (§39): neither is better
  than opus-mt overall, and both are several times slower.
- No newer German–English Opus-MT found (§40).

## 2026-12-26

Results recorded; no code or default changed on `main`.

- Banning hard words in the round trip (§35): worse on both articles. Code on
  `experiment/round-trip-ban` only.
- Pre-teaching on full texts (§36): 10 words add 0.6 to 1.4 points, not the
  1–4 of the excerpts (Rumpelstilzchen, barely longer in full, aside).
- Lumo as the meaning check (§37): lets 3 of 10 wrong swaps through.
- Cheaper meaning signals (§38): reported as not beating the dictionary
  check; unverified.

## 2026-12-25

- `benchmark.py --set KEY=VALUE` overrides a pipeline setting for one run.
  `en_stem_fix` benchmarked off and on (§33), then turned on by default: one
  edit fewer on the maintainer, a wrong one. `pipeline.LEGACY` keeps the old
  stem.
- `scripts/run_all.sh` (the §33 measurement runs) added; it stops at the
  first failing step and exits 1.

## 2026-12-23

- Deletion guards (§34), default on: no adverbial-adjective, directional or
  duration deletions, none of a *was für* focus or a split extended
  attribute, and the agreement check on deletions. Wrong deletions 10 → 4
  on six texts, no good one lost, −0.15 pts. `delete_guards=false` and
  `pipeline.LEGACY` restore the old behaviour. §33's Kafka count corrected
  (6 of 10, not 7).

- Statistics stage measured before changing gates (§33): `log_all_gates`
  logs every gate's verdict without changing decisions (identical edit
  logs on six texts); `en_stem_fix` fixes the English stem in the span and
  sense checks (off by default; removes the wrong *steigern → verbessern*);
  `scripts/gate_report.py` compares runs and summarises labels;
  `scripts/probe_gender.py` counts gender-dropped candidates that would
  pass with agreement fixed (1 token). `lab.py` also writes the edit log
  and lemma outcomes as JSON.

## 2026-12-13

- Repository created from the lab developed inside the Lichtung app's
  (private) repository; history starts fresh here. Includes the full design
  notebook (§1–22), the statistics pipeline, gates, review, round-trip
  paraphrasing, the on-device stack with timings, Apple on-device and Ollama
  model paths, Swift bridges, tests and the simulated-B1 regression baseline.
- New for the public repo: `setup_data.sh` (download and build everything),
  `build_pack.py` (the German frequency pack; byte-identical to the app's),
  `--reader` on every script (Lichtung export, plain word list, or a
  simulated A2/B1/B2 reader), `test_hygiene.py` (no personal data or local
  paths in tracked files).
- Layout: library in `src/vocab98/`, experiments in `scripts/`, tests in
  `tests/`, Swift bridges in `swift/`; `pyproject.toml`, `Makefile`, CI,
  `CITATION.cff`, `CONTRIBUTING.md`. Checked behaviour-neutral: the
  statistics pipeline's reports and edit logs are identical before and
  after on two texts × two readers.
- Fixed: `apple_rewrite.py --llm apple` read a `text` field the Swift
  bridge no longer sends; the Apple clients are now one shared module.
- Shortcut benchmark (§23): every speed change measured against the
  original. Batched parsing and generation, recount-on-change, gate order
  and review-on-request are exact; lazy gates change ties only; int8
  CTranslate2 let more wrong sentences through and its output depends on
  batch composition. Default paraphraser is now CTranslate2 float32: the
  original output at 1.8× the speed (224 s → 124 s per article).
- Qwen3 8B via Ollama benchmarked (§24): not better than Apple's on-device
  model for German, slower.
- Cognates (§25): spelling compared after normalising German conventions,
  and confirmed by the sentence's machine translation (drops false
  friends). Old rule: `pipeline.LEGACY_COGNATES`.
- Time, logic, frequency and negation adverbs are never deleted, and a
  paraphrase may not drop one without an equivalent (`keep_meaning_adverbs`).
- `docs/tradeoffs.md`: every output-changing choice with its switch, its
  measured impact and when to revisit it. `scripts/compare_settings.py`:
  word-by-word diff of two counting settings.
- Renamed to Vocab98 (`vocab98-text-simplifier`, package `vocab98`).
- Benchmarks: `make benchmark` / `make benchmark-quick` record runs in
  `benchmarks/runs/` (commit, hardware, versions, data fingerprints,
  parameters, numbers only); `docs/metrics.md` is generated from them, with
  reading verdicts from `benchmarks/readings.json`. First standard run
  recorded as the baseline.
- README rewritten: before/after example, the pipeline and the order of the
  checks as diagrams, a table of what each check catches, status,
  benchmarks, privacy, limitations, acknowledgements.
- §26: cutting sentences can't reach 98% alone (47–91% of the text);
  capped at 15% it adds 0.9–2.5 points (`scripts/trim_ceiling.py`).
- §27: audit of how the small models are used, with eight untried
  improvements ranked.

## 2026-12-14

- Public release. The repository was developed privately (11 pull requests:
  reachability, five gate fixes, cognate swaps, the gold set, trim to
  target, the model chooser, model hygiene); this public history starts
  from a single snapshot of that work. Commit ids in `benchmarks/runs/`
  and `docs/metrics.md` from before this date refer to the private history,
  and the results each PR measured are in `docs/design.md` and
  `docs/tradeoffs.md`.
