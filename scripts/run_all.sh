set -u
cd "$(dirname "$0")/.."
PY=.venv/bin/python
mkdir -p data/labels
LOG=data/labels/wp0-runs.log
: > $LOG
languagetool-server --port 8081 > data/labels/languagetool.log 2>&1 &
LT=$!
trap 'kill $LT 2>/dev/null || true' EXIT
fail() { echo "FAILED $1" >>$LOG; exit 1; }
for i in $(seq 60); do curl -s -m 2 localhost:8081/v2/languages >/dev/null && break; sleep 2; done
curl -s -m 2 localhost:8081/v2/languages >/dev/null || fail languagetool
echo "== tests $(date +%T)" >>$LOG
$PY -m unittest discover -f -s tests -t . >>$LOG 2>&1 || fail tests
lab() { label=$1; shift; echo "== $label $(date +%T)" >>$LOG; $PY scripts/lab.py --readers --vocab data/de.json --label "$label" "$@" >>$LOG 2>&1 || fail "$label"; }
lab wp0-base
lab wp0-log --set log_all_gates=true
lab wp1-stem --set log_all_gates=true --set en_stem_fix=true
lab off-dict --set log_all_gates=true --set dict_check=false
lab off-ngram --set log_all_gates=true --set ngram_check=false
lab off-colloc --set log_all_gates=true --set collocation_check=false
lab off-adverbs --set log_all_gates=true --set keep_meaning_adverbs=false
echo "== gender $(date +%T)" >>$LOG
$PY scripts/probe_gender.py --vocab data/de.json >>$LOG 2>&1 || fail gender
echo "== done $(date +%T)" >>$LOG
