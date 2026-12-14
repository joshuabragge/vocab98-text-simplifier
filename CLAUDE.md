# CLAUDE.md

Guidance for Claude Code (or any agent) working in this repo.

**Start here:** `docs/HANDOFF.md` has the current state and what's next
(a snapshot, overwritten each session, not history). `docs/CHANGELOG.md` is
the dated log of what landed. `docs/DECISIONS.md` holds cross-cutting
decisions with their rationale. `docs/design.md` is the design and lab
notebook: dated sections in order, later ones supersede earlier ones;
`§N` in code comments points there. This file holds only stable reference
material.

## What this is

A research lab that rewrites German text so one reader knows 98% of its
words, keeping the meaning. Statistics and deterministic checks first;
language models optional and gated. Public, MIT. It informs the Lichtung
app and the Web Reader for LingQ extension, whose code lives elsewhere and
is private: don't reference private paths or documents here.

## Invariants (do not break)

- **Code owns the loop.** Coverage is counted by `pipeline.Doc`, never by
  a model. Models propose; gates decide. A new model path goes through the
  same gate funnel and reports its funnel counts.
- **No personal data in tracked files.** Vocabulary exports, `data/`,
  local paths and email addresses stay out; `tests/test_hygiene.py` enforces
  it, and runs in CI. Scripts may print counts and uncovered words, never a reader's known
  words. Subagents and models are never given the vocabulary file.
- **Output-changing shortcuts are switchable.** A speed change that can
  change the output gets a flag that restores the exact earlier behaviour,
  and a benchmark of both in `docs/design.md` before it becomes a default.
  Output-neutral speed-ups need a note on why they are neutral.
- **Measured, then read.** A change to what gets edited or counted runs the
  six lab texts before and after, and someone reads the changed sentences.
  Coverage alone isn't a result: a wrong swap that raises coverage is a
  regression.
- **Same input, same output.** Every component must be deterministic and
  batch-invariant (int8 CTranslate2 wasn't, §23): check a new model or
  speed-up alone, batched and reversed before benchmarking it.
- **Every output-changing choice is in `docs/tradeoffs.md`** with its
  default, its switch, its measured impact and when to revisit it. A new
  switch or default adds or updates its row in the same change.
- **Benchmarked and recorded.** A change that can change the output runs
  `make benchmark` (`--note` naming the change), commits the new
  `benchmarks/runs/*.json` and regenerated `docs/metrics.md`, and adds
  the reading verdicts to `benchmarks/readings.json`. Don't benchmark
  while another model uses the CPU/GPU.
- **Defaults are decisions.** Changing a default in `pipeline.Params` or a
  script flag updates the README parameter table and gets a dated line in
  `docs/design.md` with the evidence.
- **Downloaded data isn't redistributed.** `scripts/setup_data.sh` fetches from
  the source; a new data source adds a row to the README licence table.

## Layout

| Path | What |
|---|---|
| `src/vocab98/pipeline.py` | Analysis, counting (`Doc`), learning value, protection, candidates, checks, the edit loop, `Params` |
| `src/vocab98/resources.py`, `readers.py`, `paths.py` | Data loading (frequency, morphology, thesaurus, dictionary, wordnet, n-grams); who knows what (`readers.load` is every script's `--reader`); where `data/` is |
| `src/vocab98/checks.py`, `agreement.py`, `anchor.py`, `review.py`, `cognates.py` | Gates: MT meaning, LanguageTool, German sanity, agreement, lexical anchoring, facts/claims review; cognate recognition (counting) |
| `src/vocab98/roundtrip.py`, `article.py` | Round-trip paraphrasing (CTranslate2 int8, PyTorch original); an article as sentences, scored |
| `src/vocab98/apple.py`, `ollama.py`, `propose.py` | Model clients (Apple on-device model and Translation, Ollama) and word proposals |
| `scripts/` | Command-line paths and experiments: `lab`, `score`, `local_pipeline`, `pivot_sentence`, `apple_sentence`, `apple_rewrite`, `compare_settings` (counting rules, word by word), calibration, baselines |
| `scripts/build/`, `scripts/setup_data.sh` | Downloads and builds into `data/` |
| `swift/` | Bridges to Apple's frameworks (binaries git-ignored, `make bridges`) |
| `tests/` | `unittest` suites; `tests/regression/` holds the committed baseline |
| `benchmarks/` | Recorded benchmark runs (`runs/*.json`, numbers only) and reading verdicts; `docs/metrics.md` is generated from them |

The library never imports from `scripts/`; scripts import only the library
(and, for calibration data, each other).

## Commands

Run from the repository root.

```bash
make setup data                                   # once
make languagetool &                               # most paths need it
make test lint                                    # fast; data-dependent tests skip without data/
make test-slow                                    # full pipeline vs baselines, ~30 min
```

LanguageTool's Homebrew server can stop after long runs; restart it before
a long benchmark. Don't time benchmarks while another model (Ollama, Apple)
is using the GPU: everything slows down, including stages you didn't change.

## Conventions

- **Git:** no direct pushes to `main`. Branch, commit, push, open a PR;
  merge to land. Commits and PRs never name the model that wrote them.
- **PRs that change output** paste before/after numbers and say how many
  changes are good on reading (template in `.github/`).
- **Writing:** plain and direct. Docs say what was measured, on what, and
  what it means; mark invented weights `[invented]` in code.
- Python 3.11+, standard `unittest`, ruff (`make lint`), no new dependency
  without a reason in the PR. Exact versions live in `requirements.txt`; `pyproject.toml` keeps ranges (light core, `models` and `dev` extras). CI installs only the light core, so keep heavy imports (torch, transformers) inside functions.
- At the end of a session with real progress: overwrite `docs/HANDOFF.md`,
  add a dated entry to `docs/CHANGELOG.md`, add results to `docs/design.md`,
  and record cross-cutting decisions in `docs/DECISIONS.md`.
