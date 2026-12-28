# Vocab98: text simplification to your vocabulary

[![CI](https://github.com/joshuabragge/vocab98-text-simplifier/actions/workflows/ci.yml/badge.svg)](https://github.com/joshuabragge/vocab98-text-simplifier/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)
![Status: research prototype](https://img.shields.io/badge/status-research%20prototype-orange.svg)

**Rewrite authentic German so that one specific learner knows 98% of its
words, and keep the meaning.** Statistics and deterministic checks do the
work; language models are optional, small, and never trusted on their own.

Reading research puts comfortable, unassisted reading at about 98% of
running words known (Hu & Nation 2000; Schmitt, Jiang & Grabe 2011).
Authentic text a B1 learner wants to read usually sits at 85–93%. Graded
readers close that gap by hand, for everyone at once. Vocab98 closes it
automatically for *your* vocabulary (a LingQ / Lichtung export or any word
list), and keeps the right 2% unknown on purpose: the words most worth
learning, glossed.

It began as research for [Lichtung](https://lichtung.xyz), a reading app
for language learners. The long-term goal is to run everything on the
phone; today it runs on a Mac.

```text
Before  Gleichzeitig wurde die Deutsche Bahn im Rahmen der Bahnreform in Form einer
        Aktiengesellschaft aufgestellt, …
After   Gleichzeitig wurde die Deutsche Bahn als Teil der Eisenbahnreform in Form einer
        Aktiengesellschaft gegründet, …

Rejected  In Deutschland finden im Schnitt täglich …  →  … im Haarschnitt täglich …
          (meaning check: "on average" became "in a haircut")
```

<sub>Examples from the Wikipedia article „Deutsche Bahn“ (CC BY-SA 4.0), one real reader's vocabulary.</sub>

**Contents:** [Status](#status) · [How it works](#how-it-works) ·
[Results](#results) · [What's been tried](#whats-been-tried) ·
[Quick start](#quick-start) ·
[Paths](#paths-through-the-pipeline) · [Your vocabulary](#your-vocabulary) ·
[Parameters](#parameters) · [Benchmarks](#benchmarks) ·
[Privacy](#privacy) · [Limitations](#limitations) ·
[Research and sources](#research-and-sources) ·
[Data and licences](#data-and-licences) · [Contributing](#contributing-roadmap-citing)

## Status

A research prototype. German only, macOS for the Apple paths (Linux for
the rest), numbers from six texts and one real reader plus simulated ones.
The code is a library (`src/vocab98`) with experiment scripts around it;
interfaces change without notice. What's decided and why:
[docs/design.md](docs/design.md) (the lab notebook) and
[docs/tradeoffs.md](docs/tradeoffs.md) (every choice, its switch and its
measured cost).

**Where it stands (2026-12-28).** The default on-device stack takes one
reader's core coverage from 81.3% to 84.1% on Deutsche Bahn and from 79.0%
to 80.5% on Energiewende, still far short of 98%. Trials since 2026-12-23
changed two defaults (deletion guards and an English stem fix, both for
fewer wrong edits), and none has raised coverage by much. The best of the
statistics plan's ideas, a learned acceptance score, adds 0.22 points and is
not switched on. Next steps: [docs/HANDOFF.md](docs/HANDOFF.md).

## How it works

```mermaid
flowchart TD
    IN["German article + your vocabulary"] --> C["1 · Count which words you know<br/><i>names, numbers, rare terms set aside;<br/>cognates and word families count as known</i>"]
    C -->|"already at 98%"| DONE["Leave the text alone"]
    C --> K["2 · Keep the best 2% to learn<br/><i>glossed, never replaced</i>"]
    K --> W["3 · Swap single words<br/><i>a synonym you know · a shorter compound · drop a modifier</i>"]
    W --> P["4 · Paraphrase hard sentences<br/><i>German → English → German, up to 12 versions each</i>"]
    P --> OUT["Simplified article + glosses + a log of every change and why"]
```

Every change in steps 3 and 4 must pass these checks, **in this order**.
The first one that fails rejects it, and the rejection is counted. All are
deterministic: no language model decides anything.

```mermaid
flowchart TD
    subgraph SP["Step 4 · sentence paraphrases"]
        direction TB
        S(["candidate paraphrase"]) --> S1["1 Gain<br/>fewer unknown words"]
        S1 --> S2["2 Facts<br/>names, numbers, roles kept"]
        S2 --> S3["3 Time and logic<br/>words kept"]
        S3 --> S4["4 Anchors<br/>new nouns related"]
        S4 --> S5["5 Real German<br/>every word exists"]
        S5 --> S6["6 Agreement<br/>case, number, gender"]
        S6 --> S7["7 Fit<br/>reads naturally"]
        S7 --> S8["8 Grammar<br/>no new errors"]
        S8 --> S9["9 Meaning both ways<br/>independent translator"]
        S9 --> SA(["apply"])
    end
    subgraph WS["Step 3 · word swaps"]
        direction TB
        W(["candidate swap"]) --> W1["1 Meaning<br/>translation still matches"]
        W1 --> W2["2 Sense<br/>dictionary agrees"]
        W2 --> W3["3 Local meaning<br/>swapped words match"]
        W3 --> W4["4 Fit<br/>reads naturally"]
        W4 --> W5["5 Word pair<br/>attested together"]
        W5 --> W6["6 Grammar<br/>no new errors"]
        W6 --> WA(["apply"])
    end
```

| Check | How it works | Catches (real examples) |
|---|---|---|
| Meaning | Translate before and after to English (opus-mt); compare with chrF and sentence embeddings | *im Schnitt* → *im Haarschnitt* |
| Sense | The new word must share an English dictionary translation (WikDict) with the old word's meaning in this sentence | *befördern* → *schaffen* ("transport" → "manage") |
| Local meaning | Compare only the English words the swap changed | *Fahrgast* → *Gast* |
| Fit | A trigram model over 5M German sentences, normalised so common words don't win for being common | *Leiter* → *Punkt* |
| Word pair | The old word pair occurs in the corpus and the new one never does | *eine gesamte Kontrolle* |
| Grammar | LanguageTool reports no new error | wrong endings, cases |
| Gain | The paraphrase has fewer words you don't know | most candidates stop here |
| Facts | Names, numbers, units, quoted terms and roles (*Vorstand* ≠ *Vorsitzender*) must survive | *Vorstand* → *Chef* |
| Time and logic | *vorher, fortan, insofern, rund, nicht* … stay, or an equivalent replaces them | *fortan* dropped |
| Anchors | Every rarer noun the paraphrase adds must relate to a word it removed (synonym, compound part, ≥2 shared translations) | *Kapital* → *Hauptstadt* |
| Real German | Every new word exists; no doubled words | *Millionen Millionen*, *Aktionare* |
| Agreement | Subject–verb and noun-phrase agreement on the parse, new errors only | *Die Passagiere half*, *ein Aktiengesellschaft* |
| Meaning both ways | Translate with a *different* translator (Apple's), then check entailment in both directions (NLI): nothing lost, nothing added | dropped or added claims |

The cheap checks run on every candidate; the slow ones (grammar, meaning
both ways) only on the best few. The known holes, and how to close each,
are in [docs/tradeoffs.md](docs/tradeoffs.md#6-known-gate-gaps-open).
Optional language-model paths (Apple's on-device model, an open model via
Ollama, a cloud model) only *propose* candidates, which go through the same
checks.

Principles: **code owns the loop** (coverage is counted, never estimated
by a model) · **the smallest change wins** (nothing, delete, swap a word,
paraphrase a sentence) · **every rejection has a counted reason** · **same
input, same output** (every component is deterministic and batch-invariant)
· **measured, then read** (a coverage gain from a wrong swap is a
regression).

## Results

Deutsche Bahn (Wikipedia, ~800 words), one real learner's LingQ export
(~13,500 entries, LingQ level 3 and up counted known), target 98%. "Core"
coverage sets aside names, numbers and rare terms; "good on reading" is a
hand review of every change.

| Approach | Core coverage | Changes | Good on reading | Time (M-series Mac) | Runs where |
|---|---|---|---|---|---|
| Original | 80.8% | | | | |
| Statistics only | 81.5% | 6 words | 5/6 | ~1 min | on device |
| Apple on-device model + gates | 84.4% | 22 sentences | ~17/22 | ~27 min | on device |
| Round trip + gates | 84.4% | 23 sentences | 20/23 | ~5 min | on device |
| **Statistics → round trip (the default on-device stack)** | **84.1%** (from 81.3%) | 13 sentences | **10/13** (2 borderline, 1 wrong) | ~2 min | on device |
| Qwen3 8B (open model, Ollama) + gates | 83.7% | 17 sentences | ~7/17 | ~34 min | on device |
| Claude Haiku rewrite + review loop | 95.3% | full rewrite | 1 problem left | a few min | cloud |

The default row is the latest standard run (2026-12-25) under the current
counting rules (§25), under which the original is at 81.3%; its changes were
read by Claude, not yet reviewed by the maintainer. The other rows were
measured earlier, under the earlier cognate rule, which counts about half a
point less on this article.

Reproducible numbers for the current code, with hardware and timings, are
in [docs/metrics.md](docs/metrics.md).

Reading of it so far: statistics and translation-based paraphrase add
about 3 points of coverage on Deutsche Bahn and 1.5 on Energiewende, entirely
on the device, with a few wrong changes. Closing the rest of the gap takes a
stronger generative model, today in the cloud, with the same deterministic
review around it. Six texts, more numbers and every failure case:
[docs/design.md](docs/design.md).

## What's been tried

Points are core coverage. § numbers are sections of
[docs/design.md](docs/design.md). Since 2026-12-23 the edits have been judged
by Claude's reading, not yet reviewed by the maintainer.

### In the default

| What | Result | § |
|---|---|---|
| Cognates counted as known, confirmed in context | +16 words recognised, all correct, against the earlier rule | 25 |
| Cognate nouns as swap targets | 3 of 3 accepted swaps good (verbs, adjectives, adverbs: 0 of 5, so off) | 29 (code) |
| Statistics stage, then round-trip translation | the on-device stack above | 22, 23 |
| Never deleting time, logic, frequency or negation adverbs | blocked 7 deletions, all meaning losses | 25 |
| Deletion guards | wrong deletions 10 → 4 on six texts, −0.15 points | 34 |
| English stem fix | one wrong edit fewer, −0.02 points | 33 |
| Gate fixes: noun counts, number hedges, mood, re-inflected compounds | close holes found in §23–24 | 29 (code) |

### Built or measured, not switched on

| What | Result | § |
|---|---|---|
| Learned acceptance score in place of four word gates | +0.22 points; 44 good / 7 wrong edits against 34 / 5 (branch `experiment/plan-ideas`) | 41 |
| Odenet synonyms + filler rule + PMI collocation score + n-gram ranking | +0.12 points (same branch) | 41 |
| The other plan ideas (more candidate sources, a word-vector sense signal, n-gram ranking and thresholds) | −0.05 to +0.06 points each (same branch) | 41 |
| Clause-level cuts | none of 16 new cuts read as good (same branch) | 41 |
| Cutting sentences to reach the target (`trim_to_target`) | ceiling +0.9 to +2.5 points at a 15% cut | 26 |
| A small model choosing among vetted swaps (`lab.py --choose`) | no result recorded here | 27 |
| Stricter meaning threshold and a form check on model rewrites | fewer wrong changes, no good one lost on unseen text; not yet tried on the round trip (branch `experiment/translator-round-trip`) | 39 |
| Compression before replacing (`compress`) | 30–40% fewer glosses on Wikipedia; breaks stories | 10, 11 |
| Frequency swaps (`frequency_swaps`) | 4 of 5 good; no coverage change by design | 11 |
| int8 paraphraser (smaller) | output depends on the batch; 6 of 22 wrong against 1 of 16 | 23 |
| Embedding dictionary match | 0 to +0.4 points, 4 of 11 new swaps wrong | 12 |
| Broader nouns (`hypernyms`) | 6 of 7 swaps wrong | 13 |

### Models and other ideas

| What | Result on Deutsche Bahn unless noted | § |
|---|---|---|
| Claude Haiku rewrite and review (cloud) | 95.3%; the only path near 98% | 17, 18 |
| Apple on-device model, sentence rewrites | 84.4%, about 17 of 22 good | 19, 20 |
| Apple model proposing single words | no gain (1 good of 6) | 21 |
| Qwen3 8B | 83.7%, about 7 of 17 good | 24 |
| MiniCPM5 and Gemma 4 E4B rewriting after the defaults | MiniCPM5 +0.7 to 1.2 points counting good changes only; Gemma less; about a third or more of changes wrong | 39 |
| TranslateGemma and Index-Translate in the round trip | neither better than opus-mt, several times slower | 39 |
| A newer German–English Opus-MT | none found | 40 |
| Banning hard words in the round trip | worse on both articles (84.08 → 83.25%, Energiewende 80.52 → 80.10%); branch `experiment/round-trip-ban` | 35 |
| Lumo as the meaning check (cloud) | lets 3 of 10 wrong swaps through | 37 |
| Cheaper meaning signals | reported as no better than the dictionary check; not verified | 38 |
| Pre-teaching 10 words on full-length texts | +0.6 to 1.4 points | 36 |
| Pre-teaching words chosen from other texts | 10 words add 0.23 points, against 2.52 from the text's own list (excerpts) | 41 |
| Reader probability model | predicts which words the reader knows better than frequency alone (AUC 0.71 against 0.63); a different count, needs a decision | 41 |
| Mined multi-word patterns | at most 0.11 points; not built | 41 |

## Quick start

macOS with Apple silicon (Linux works for everything but the Apple paths),
Python 3.11+, ~3 GB of disk.

```bash
brew install languagetool
make setup          # .venv with pinned dependencies, the spaCy model and this package
make data           # downloads ~1.2 GB, builds the rest, 10–15 min
make languagetool & # leave it running
.venv/bin/python scripts/score.py data/texts/wiki-deutsche_bahn.txt --reader B1
```

Optional: `make bridges` for Apple's on-device model and Translation
framework (macOS 26, see `swift/README.md`), and Ollama for open models.
`make help` lists everything.

Tests (`make test`, `make test-slow`, `make lint`): the fast suites run in
seconds and skip what needs data that isn't built; the slow suite runs the
full pipeline against the regression baselines (~30 min). CI runs the fast
suites and ruff on every pull request.

## Paths through the pipeline

Run from the repository root. Every script takes `--reader` (see
[Your vocabulary](#your-vocabulary)); text files have one paragraph per line.

| Path | Command | Needs |
|---|---|---|
| Score a text, change nothing | `scripts/score.py text.txt` | |
| Statistics: grid of texts × readers × settings, with reports | `scripts/lab.py` | LanguageTool |
| **On-device stack** (statistics → round trip, timed) | `scripts/local_pipeline.py text.txt --out data/local/x` | LanguageTool, macOS 26 for Apple Translation |
| Round trip alone | `scripts/pivot_sentence.py text.txt --out data/pivot` | LanguageTool |
| Sentence rewriter: a model proposes, gates decide | `scripts/apple_sentence.py text.txt --out data/x --llm apple` | macOS 26 (Apple Intelligence on) |
| Same with an open local model | `scripts/apple_sentence.py … --llm ollama:qwen3:8b` | [Ollama](https://ollama.com) |
| Paragraph rewrite → review → fix | `scripts/apple_rewrite.py text.txt --out data/x --llm apple` | LanguageTool |
| Model proposes single words for the statistics stage | `scripts/lab.py --llm apple` | macOS 26 |
| Compression first (news, Wikipedia; never stories) | `scripts/lab.py --set compress=true` | |
| Review any rewrite: facts, claims, grammar | `python -m vocab98.review original.txt rewrite.txt` | LanguageTool |

A cloud model (Claude Haiku) was driven as an agent with `score.py` and the
review as its tools; there's no script for that path yet.

### Repository layout

| Path | What |
|---|---|
| `src/vocab98/` | The library: `pipeline` (counting, learning value, edits, checks, `Params`), `resources`, `readers`, gates (`checks`, `agreement`, `anchor`, `review`), `ngram`, `compress`, `roundtrip`, `article`, `cognates`, model clients (`apple`, `ollama`, `propose`) |
| `scripts/` | Experiments and command-line paths (table above), calibration, baselines |
| `scripts/build/`, `scripts/setup_data.sh` | Download sources and build `data/` |
| `swift/` | Bridges to Apple's on-device model and Translation framework |
| `tests/` | `unittest` suites and the committed regression baseline |
| `benchmarks/` | Recorded benchmark runs and reading verdicts ([docs/metrics.md](docs/metrics.md) is generated from them) |
| `docs/` | Design notebook, trade-off ledger, metrics, decisions, changelog, handoff |
| `data/` | Downloads, built resources, your vocabulary, run output (git-ignored) |

## Your vocabulary

`--reader` (and `scripts/lab.py --vocab`) accepts:

- **A Lichtung export**: Lichtung → Settings → Languages → German → Export
  German Vocabulary as JSON. `--known-min-level` sets what counts as known
  (3 = LingQ level 3 and up, the default; 5 = Known only); levels below the
  cut-off count as "learning".
- **A word list**: a `.txt` file, one known word per line (any inflected
  form; each also marks its lemma known).
- **`A2`, `B1`, `B2`**: a simulated reader, sampling known lemmas with
  P(known | Zipf z) = σ(6 · (z − θ)), θ set for 2,000 / 3,500 / 6,000 lemmas.

Keep your vocabulary in `data/` (git-ignored). Scripts print counts and
the uncovered words, never your known words.

## Parameters

Every field of `pipeline.Params` can be set on the command line with
`scripts/lab.py --set name=value`. Each one's measured effect on the output,
and when to revisit it, is in [docs/tradeoffs.md](docs/tradeoffs.md).
`scripts/compare_settings.py` shows, word by word, what a change to the
counting rules does. The ones that matter most:

| Parameter | Default | What it does |
|---|---|---|
| `target` | 0.98 | Coverage to reach; the loop stops there |
| `floor` | 0.88 | Below this, the text is reported as too hard rather than edited |
| `protect_mode`, `protect_min_value` | `value`, 4.0 | Which unknown words stay (the learning budget, `1 − target`) |
| `edit_order` | `value` | Edit the least learnable words first (`count`: most frequent first) |
| `exclude_terms`, `term_max_zipf` | on, 3.0 | Rare nouns, adjectives, adverbs leave the count, like names |
| `exclude_acronyms` | on | DDR, SED, BMV leave the count |
| `cognates_known` | on | *Infrastruktur*, *Konflikt*, *spinnen* count as known: an English translation spelled alike |
| `cognate_match`, `cognate_context` | `normalised`, on | Compare spellings after mapping German conventions onto English (k/z→c, -ieren→-ate …); confirm with the sentence's machine translation, which drops false friends (*Wende*, *Novelle*, *Konzern*). `raw`, off, `cognate_min_len=5` is the old rule |
| `word_families_known` | on | *Unabhängigkeit* is known if *abhängig* is |
| `known_zipf_floor`, `floor_needs_general` | 5.0, on | Very common words (≈ top 900) count as known, if common in news *and* general German |
| `gloss_once_nouns` | on | A repeated unknown noun is glossed once, then counts as covered |
| `delete`, `substitute`, `compound_heads` | on | The three statistical edit kinds |
| `cognate_swaps` | `nouns` | Allow an unknown cognate noun as a synonym (`all`, `off`) |
| `trim_to_target` | off | After the edits, cut list-like sentences to reach the target, at most 15% of words; never for stories (§26) |
| `keep_meaning_adverbs` | on | Never delete time, logic, frequency or negation adverbs (*vorher*, *insofern*, *langfristig*) |
| `delete_guards` | on | Never delete an adverbial adjective, a directional adverb, a duration, the focus of *was für*, or a split extended attribute; agreement check on deletions (§34) |
| `dict_check`, `dict_match` | on, `exact` | A synonym must share an English gloss with the original's sense |
| `collocation_check`, `ngram_check`, `ngram_min_delta` | on, on, −1.0 | Corpus-based context fit |
| `en_stem_fix` | on | English stem that matches *merge*/*merged*, *stop*/*stopped* when finding the edited word's chunk and sense (§33) |
| `log_all_gates` | off | Run and log every gate on every attempt (`Attempt.gates`); decisions unchanged (§33) |
| `chrf_min`, `cos_min`, `span_cos_min` | 55, 0.85, 0.50 | Meaning thresholds (English chrF and embeddings) |
| `agreement_check` | off | Subject–verb and noun-phrase agreement on every swap (always on for model proposals) |
| `compress`, `compress_keep` | off, 0.70 | Extractive compression before replacing; never for stories |
| `frequency_swaps` | off | Allow an unknown but much more common synonym |
| `learning_swaps` | off | Prefer synonyms the reader is learning |
| `hypernyms` | off | Broader nouns from Odenet (6 of 7 were wrong) |
| `checks` | on | `false` accepts every swap: the ceiling for statistics alone |

`scripts/local_pipeline.py` (the on-device stack):

| Flag | Default | What it does |
|---|---|---|
| `--rounds` | 2 | Round-trip passes (round two paraphrases round one's output) |
| `--entail-min` | 0.5 | Minimum NLI entailment, both directions |
| `--ngram-min` | −1.0 | Minimum trigram fit versus the original |
| `--generator` | `ct2-fp32` | Paraphraser: CTranslate2 float32 (same output as `hf`, the original PyTorch models, 1.8× faster); `ct2-int8` is 4× smaller but batch-dependent and less precise |
| `--exhaustive` | off | Run the expensive gates on every survivor, not just until one passes |
| `--review` | off | Run the full review on the result |

## Benchmarks

`make benchmark` runs the standard suite (six texts for counting and the
statistics stage, two articles through the on-device stack; ~20 min) and
records the run in `benchmarks/runs/` with the commit, hardware, OS,
package versions, data fingerprints and every parameter.
[docs/metrics.md](docs/metrics.md) is regenerated from all runs, with
deltas against the previous one. `make benchmark-quick` measures the
counting rules only (~1 min). Coverage needs a human read of the changes
before it counts as a result: verdicts go in `benchmarks/readings.json`.

## Privacy

Everything runs locally except the optional cloud-model path. Your
vocabulary stays in `data/` (git-ignored) and is never sent anywhere;
scripts print counts and the words you *don't* know, never the ones you
do, and benchmark records hold numbers only. A test (`tests/test_hygiene.py`,
run in CI) fails if a tracked file contains a local path or an email
address, or if a vocabulary file is ever committed.

## Limitations

- **German only**, and cognates assume an English-speaking reader.
- **98% by count isn't 98% felt.** Coverage is a proxy for
  comprehension; only reading the output tells.
- **Small evidence base:** six texts, one real reader and simulated ones;
  the gate thresholds were tuned on two articles. The gold set of labelled
  changes (110 pairs) is mostly from those same two.
- **On device, the gap stays large:** statistics and paraphrase add about
  1.5 to 3 points; reaching 98% from the mid-80s has so far needed a cloud
  model.
- **Checks have known holes:** preposition valency (*Steigerung auf* →
  *um*), relation changes (*nach* → *laut*), agreement the parser can't see.
  Listed with fixes in [docs/tradeoffs.md](docs/tradeoffs.md).
- **LanguageTool is a Java server**, the slowest check and not available on
  iOS.
- **Rewrites are derivative works** of their source texts; keep them local
  unless the source's licence allows sharing.

## Research and sources

Coverage and vocabulary:

- Hu, M. & Nation, I.S.P. (2000). Unknown vocabulary density and reading comprehension. *Reading in a Foreign Language* 13(1).
- Schmitt, N., Jiang, X. & Grabe, W. (2011). The percentage of words known in a text and reading comprehension. *The Modern Language Journal* 95(1).
- Laufer, B. & Ravenhorst-Kalovski, G.C. (2010). Lexical threshold revisited. *Reading in a Foreign Language* 22(1).
- Nation, I.S.P. (2006). How large a vocabulary is needed for reading and listening? *Canadian Modern Language Review* 63(1).
- Milton, J. (2010). The development of vocabulary breadth across the CEFR levels. *EUROSLA Monographs* 1. (simulated reader sizes)
- Pellicer-Sánchez, A. (2016). Incidental L2 vocabulary acquisition from and while reading. *Studies in Second Language Acquisition* 38(1). (repeats cap in learning value)
- van Heuven, W.J.B., Mandera, P., Keuleers, E. & Brysbaert, M. (2014). SUBTLEX-UK. *Quarterly Journal of Experimental Psychology* 67(6). (the Zipf scale)

Methods:

- Brants, T. et al. (2007). Large language models in machine translation. *EMNLP-CoNLL*. (Stupid Backoff trigram model)
- Pauls, A. & Klein, D. (2012). Large-scale syntactic language modeling with treelets. *ACL*. (SLOR normalisation)
- Popović, M. (2015). chrF: character n-gram F-score for automatic MT evaluation. *WMT*.
- Reimers, N. & Gurevych, I. (2019). Sentence-BERT. *EMNLP*. (sentence embeddings)
- Mihalcea, R. & Tarau, P. (2004). TextRank. *EMNLP*. Carbonell, J. & Goldstein, J. (1998). MMR. *SIGIR*. (compression)
- Mallinson, J., Sennrich, R. & Lapata, M. (2017). Paraphrasing revisited with neural machine translation. *EACL*. (round-trip paraphrase)
- Tiedemann, J. & Thottingal, S. (2020). OPUS-MT: building open translation services for the world. *EAMT*.
- He, P. et al. (2021). DeBERTa. *ICLR*; NLI model: [MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli](https://huggingface.co/MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli).
- Naber, D. (2003). *A rule-based style and grammar checker* (LanguageTool).

Resources:

- Goldhahn, D., Eckart, T. & Quasthoff, U. (2012). Building large monolingual dictionaries at the Leipzig Corpora Collection. *LREC*.
- Naber, D. (2005). OpenThesaurus: ein offenes deutsches Wortnetz.
- Siegel, M. & Bond, F. (2021). OdeNet: compiling a German wordnet from other resources. *GWC*.
- [WikDict](https://www.wikdict.com) (from Wiktionary), [spaCy](https://spacy.io), [CTranslate2](https://github.com/OpenNMT/CTranslate2).

## Data and licences

The code is MIT. Nothing below is redistributed here: `make data`
downloads each from its source, and each keeps its own licence.

| Data / model | Used for | Licence |
|---|---|---|
| Leipzig Corpora Collection: German news 2022–2024, web 2021, mixed 2011 | word frequency, morphology, bigrams, trigram model | CC BY (Leipzig terms of usage) |
| OpenThesaurus | synonyms | LGPL 2.1 |
| WikDict de-en | dictionary sense, cognates | CC BY-SA |
| Odenet (Open German WordNet) | broader nouns (off by default) | CC BY-SA 4.0 |
| spaCy `de_core_news_lg` | analysis | MIT |
| Helsinki-NLP opus-mt de-en, en-de | meaning checks, round trip | CC BY 4.0 |
| all-MiniLM-L6-v2 | sentence embeddings | Apache 2.0 |
| DeBERTa-v3-large NLI (MoritzLaurer) | claims both ways | MIT |
| LanguageTool | grammar | LGPL 2.1 |
| Test texts: 4 Wikipedia articles, Kafka (Project Gutenberg), Grimm 1857 (Wikisource) | lab texts | CC BY-SA 4.0 / public domain |

Rewritten articles are derivative works of their source; keep them local
unless the source's licence allows sharing.

## Contributing, roadmap, citing

- **Contributing:** see [CONTRIBUTING.md](CONTRIBUTING.md). Changes that
  can change the output come with before/after benchmark numbers and a
  read of the changed sentences.
- **Roadmap:** [docs/HANDOFF.md](docs/HANDOFF.md) (current state and
  next steps) and the open gaps in [docs/tradeoffs.md](docs/tradeoffs.md).
- **Citing:** [CITATION.cff](CITATION.cff) (GitHub's "Cite this
  repository" button).
- **Acknowledgements:** the Leipzig Corpora Collection, OpenThesaurus,
  WikDict and Wiktionary, Odenet, Helsinki-NLP's OPUS-MT, spaCy,
  LanguageTool, CTranslate2 and the authors of the models and papers
  above: this project is mostly careful plumbing between their work.
- **License:** MIT for the code ([LICENSE](LICENSE)); data and models keep
  their own licences (above).
