#!/usr/bin/env bash
# Download the open data sources and build everything the lab reads into
# data/ (git-ignored). Safe to re-run: finished steps are skipped.
# About 1.2 GB of downloads and 10-15 minutes on a recent Mac.
#
#   make setup data        (or: scripts/setup_data.sh, from anywhere)
#
# Licences of what this fetches: see "Data and licences" in the README.
set -euo pipefail
cd "$(dirname "$0")/.."   # repository root: data/ lives there
PY=.venv/bin/python
UA="vocab98-text-simplifier (https://github.com/joshuabragge/vocab98-text-simplifier)"
LEIPZIG=https://downloads.wortschatz-leipzig.de/corpora

fetch() {  # fetch <url> <dest>
  [ -s "$2" ] && return 0
  mkdir -p "$(dirname "$2")"
  echo "↓ $2"
  curl -fL --retry 3 -A "$UA" -o "$2.part" "$1" && mv "$2.part" "$2"
}

build() {  # build <output> <command...>
  local out=$1; shift
  [ -e "$out" ] && return 0
  echo "⚙ $out"
  "$@"
}

# -- sources ------------------------------------------------------------------
for c in deu_news_2024_1M deu_news_2023_1M deu_news_2022_1M deu-de_web_2021_1M deu_mixed-typical_2011_1M; do
  fetch "$LEIPZIG/$c.tar.gz" "data/raw/leipzig/$c.tar.gz"
done
fetch https://www.openthesaurus.de/export/OpenThesaurus-Textversion.zip data/raw/openthesaurus/OpenThesaurus-Textversion.zip
[ -s data/raw/openthesaurus/openthesaurus.txt ] || unzip -o -q -d data/raw/openthesaurus data/raw/openthesaurus/OpenThesaurus-Textversion.zip
fetch https://download.wikdict.com/dictionaries/sqlite/2/de-en.sqlite3 data/raw/wikdict/de-en.sqlite3
fetch https://raw.githubusercontent.com/hdaSprachtechnologie/odenet/master/odenet/wordnet/deWordNet.xml data/raw/odenet/deWordNet.xml

# -- test texts ---------------------------------------------------------------
WIKI="https://de.wikipedia.org/w/api.php?action=query&prop=extracts&explaintext=1&format=json&titles="
for t in Berliner_Mauer Deutsche_Bahn Energiewende_in_Deutschland Westliche_Honigbiene; do
  fetch "$WIKI$t" "data/raw/texts/wiki-$t.json"
done
fetch https://www.gutenberg.org/cache/epub/22367/pg22367.txt data/raw/texts/kafka.txt
fetch "https://de.wikisource.org/w/index.php?title=Rumpelstilzchen_(1857)&action=render" data/raw/texts/rumpel.html
build data/texts $PY scripts/build/prepare_texts.py --words 800

# -- built resources ----------------------------------------------------------
NEWS24=data/raw/leipzig/deu_news_2024_1M.tar.gz
build data/packs/freq-de.tsv.gz $PY scripts/build/build_pack.py "$NEWS24"
build data/morph-de.json.gz $PY scripts/build/build_morph.py --corpus "$NEWS24" --out data/morph-de.json.gz
build data/bigrams-de.sqlite $PY scripts/build/build_bigrams.py --corpus "$NEWS24" --out data/bigrams-de.sqlite
build data/general-zipf.json.gz $PY scripts/build/build_general.py --out data/general-zipf.json.gz \
  data/raw/leipzig/deu-de_web_2021_1M.tar.gz data/raw/leipzig/deu_mixed-typical_2011_1M.tar.gz
build data/ngram-de/meta.json $PY scripts/build/build_ngrams.py --out data/ngram-de data/raw/leipzig/*.tar.gz

# -- translation models for the round trip and the cognate check -------------
# float32 (default, 284 MB each); int8 (73 MB each) only for comparisons (§23)
for pair in de-en en-de; do
  build "data/ct2-fp32/opus-mt-$pair" .venv/bin/ct2-transformers-converter \
    --model "Helsinki-NLP/opus-mt-$pair" --output_dir "data/ct2-fp32/opus-mt-$pair"
  build "data/ct2/opus-mt-$pair" .venv/bin/ct2-transformers-converter \
    --model "Helsinki-NLP/opus-mt-$pair" --output_dir "data/ct2/opus-mt-$pair" --quantization int8
done

echo "✓ data ready. Start LanguageTool (make languagetool) and try: .venv/bin/python scripts/score.py data/texts/wiki-deutsche_bahn.txt --reader B1"
