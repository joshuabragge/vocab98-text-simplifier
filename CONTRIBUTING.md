# Contributing

Thanks for looking. This is a research lab, so a contribution is usually
an experiment: a new gate, a new candidate source, a new language, or a
better default, with evidence.

1. `make setup data`, then `make test`. The full regression check is
   `make test-slow`.
2. Branch from `main` and open a pull request. `main` only changes through PRs.
3. **If your change can change the output,** run `make benchmark
   NOTE="…"` (and on `main` first if there's no recent run), commit the
   new file in `benchmarks/runs/` and the regenerated `docs/metrics.md`,
   and say in the PR how many of the changes are good when you read them
   (`benchmarks/readings.json`). Coverage alone isn't a result, because a wrong swap that raises
   coverage is a regression. Add what you learned as a dated section in
   `docs/design.md`.
4. **If it's a speed change,** say whether it can change the output. If it
   can, give it a switch that restores the old behaviour, and benchmark both.
5. Never commit a vocabulary export or anything under `data/`. CI runs a
   hygiene test that fails on local paths and email addresses in tracked
   files.

If `docs/metrics.md` conflicts when merging, take either side and run
`.venv/bin/python scripts/benchmark.py --report`: it's generated from the
run files, which never conflict.

New data sources need a row in the README's licence table, and are
downloaded by `scripts/setup_data.sh` rather than committed.
