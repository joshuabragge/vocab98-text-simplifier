# Swift bridges (macOS 26)

Two small command-line bridges to Apple's on-device frameworks, driven by
the Python scripts over stdin/stdout, one JSON object per line. Binaries
are git-ignored; build them once:

```bash
make bridges                                   # from the repository root
swift/applefm/applefm --check                  # model availability and supported languages
swift/appletranslate/appletranslate --check de en   # pair status (download it in System Settings if needed)
```

The Python clients are in `src/vocab98/apple.py`.

- **applefm**: Apple's on-device language model (FoundationModels).
  Modes `text`, `rewrite` (a sentence plus an explicit replacement list,
  `@Generable`), `alternatives` (up to three words), `bool`. Greedy for one
  sample, seeded sampling for several, so runs are reproducible. Used by
  `scripts/apple_rewrite.py`, `apple_sentence.py`, `judge_eval.py` and
  `lab.py --llm apple`.
- **appletranslate**: Apple's on-device Translation framework, headless
  (`TranslationSession(installedSource:target:)`). The round-trip stage's
  independent meaning check (`scripts/local_pipeline.py`): the paraphrases come from
  opus-mt, so checking them through opus-mt again would share its blind spots.
