# Run from the repository root. `make help` lists the targets.
PY := .venv/bin/python

.PHONY: help setup data bridges languagetool test test-slow lint format benchmark benchmark-quick

help:  ## list targets
	@grep -E '^[a-z-]+:.*## ' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  %-13s %s\n", $$1, $$2}'

setup:  ## virtualenv with the pinned dependencies and this package
	python3 -m venv .venv
	$(PY) -m pip install --upgrade pip
	$(PY) -m pip install -r requirements.txt

data:  ## download sources and build data/ (~1.2 GB, 10-15 min)
	scripts/setup_data.sh

bridges:  ## build the Swift bridges to Apple's frameworks (macOS 26)
	cd swift/applefm && swiftc -O -parse-as-library main.swift -o applefm
	cd swift/appletranslate && swiftc -O -parse-as-library main.swift -o appletranslate

languagetool:  ## start LanguageTool on :8081 (brew install languagetool)
	languagetool-server --port 8081

test:  ## fast tests; data-dependent ones skip if data/ isn't built
	$(PY) -m unittest discover -s tests -t .

test-slow:  ## full pipeline against the regression baselines (~30 min)
	VOCAB98_SLOW=1 $(PY) -m unittest tests.test_regression

benchmark:  ## standard benchmark → benchmarks/runs/ + docs/metrics.md (~20 min; LanguageTool on)
	$(PY) scripts/benchmark.py --suite standard --note "$(NOTE)"

benchmark-quick:  ## counting-only benchmark (~1 min)
	$(PY) scripts/benchmark.py --suite quick --note "$(NOTE)"

lint:  ## ruff
	.venv/bin/ruff check .

format:  ## ruff autofix (imports, simple issues)
	.venv/bin/ruff check --fix .
