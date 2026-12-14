"""Calibrate ngram_min_delta on swaps hand-reviewed this session (spec §9–12).

Finds each labelled (word → replacement) pair in the attempt logs of past
runs, scores the logged sentence pair with the n-gram model, and prints how
well thresholds separate good from bad.

    .venv/bin/python scripts/calibrate_ngram.py
"""

from __future__ import annotations

import glob
import json
import pathlib
import sys

from vocab98.ngram import NgramModel, words

SLOR = "--raw" not in sys.argv

GOOD = [("äußerst", "sehr"), ("üblicherweise", "normalerweise"), ("steigern", "erhöhen"),
        ("ablösen", "ersetzen"), ("verbergen", "verstecken"), ("verwenden", "nutzen"),
        ("vollständig", "komplett"), ("Arbeitnehmer", "Mitarbeiter"), ("stilllegen", "schließen"),
        ("identisch", "gleich"), ("untersuchen", "studieren"), ("konventionell", "traditionell"),
        ("herbeiführen", "bewirken"), ("Erdöl", "Öl"), ("Realisierung", "Umsetzung"),
        ("zukünftig", "künftig"), ("verlaufen", "laufen"), ("zumeist", "meist"), ("sonstig", "anderer"),
        ("vorher", "zuvor"), ("auftauchen", "erscheinen"), ("erteilen", "geben"),
        ("eintragen", "aufnehmen"), ("überdies", "auch"), ("Gut", "Produkt"), ("ansteigen", "zunehmen"),
        ("existieren", "bestehen"), ("grenzüberschreitend", "international")]
BAD = [("Rad", "Fahrrad"), ("erzeugen", "schaffen"), ("wesentlich", "wichtig"),
       ("Unabhängigkeit", "Freiheit"), ("ferner", "zumal"), ("stoppen", "halten"),
       ("gebräuchlich", "gewöhnlich"), ("Zusammenbruch", "Einbruch"), ("zurücklegen", "überwinden"),
       ("zurücklegen", "aufgeben"), ("berufen", "verpflichten"), ("bestreiten", "bezahlen"),
       ("Veräußerung", "Ausgabe"), ("befördern", "schaffen"), ("ausmachen", "erkennen"),
       ("ablösen", "entfernen"), ("Zahl", "Nummer"), ("existieren", "geben"), ("erbringen", "bringen"),
       ("bestehen", "überleben"), ("gebräuchlich", "traditionell"), ("Druck", "Stress"),
       ("zusammenführen", "sammeln"), ("Bett", "Lager"), ("frisch", "kühl")]


def main() -> None:
    lm = NgramModel.load(pathlib.Path("data/ngram-de"))
    found: dict[tuple[str, str], tuple[str, str]] = {}
    for f in sorted(glob.glob("data/runs/*/attempts-*.jsonl")):
        for line in open(f, encoding="utf-8"):
            a = json.loads(line)
            pair = (a["key"], a["new"])
            if a["kind"] in ("synonym", "frequency", "learning") and pair not in found:
                found[pair] = (a["before"], a["after"])
    rows = []
    for label, pairs in (("good", GOOD), ("bad", BAD)):
        for pair in pairs:
            if pair not in found:
                print(f"  (not in logs: {pair})")
                continue
            b, a = found[pair]
            delta = lm.compare(words(b), words(a), slor=SLOR)
            rows.append((label, pair, delta))
    rows.sort(key=lambda r: (r[2] is None, r[2] if r[2] is not None else 0))
    for label, (o, n), delta in rows:
        print(f"{label:4} {o:>20} → {n:<15} {delta if delta is None else round(delta, 2)}")
    print("\nthreshold  good kept  bad rejected")
    good = [d for lab, _, d in rows if lab == "good" and d is not None]
    bad = [d for lab, _, d in rows if lab == "bad" and d is not None]
    for t in (-0.5, -1.0, -1.5, -2.0, -2.5, -3.0, -4.0):
        print(f"{t:9}  {sum(d >= t for d in good):3}/{len(good)}      {sum(d < t for d in bad):3}/{len(bad)}")


if __name__ == "__main__":
    main()
