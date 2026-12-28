"""Experiment (statistics plan WP3): fit the swap-acceptance score, one model
per held-out text, and compare it with the hand gates on the labelled
attempts. Prints counts only; weights go to data/ideas/models/.

    .venv/bin/python scripts/train_acceptance.py RUN [RUN ...] --labels FILE.jsonl ...

Attempts come from runs made with log_all_gates=true; verdicts from
benchmarks/idea-judgements.json (accepted edits) and the label files.
"""

from __future__ import annotations

import argparse
import json
import pathlib

import idea_bench
import numpy as np

from vocab98 import acceptance, resources
from vocab98.pipeline import SWAP_KINDS

SWAPS = (*SWAP_KINDS, "head")


def rows(runs: list[pathlib.Path], label_files: list[pathlib.Path]) -> list[dict]:
    """Labelled swap attempts, one per (text, word, replacement, sentence)."""
    verdict = {}
    for f in label_files:
        for r in idea_bench.jsonl(f):
            text = (r.get("text") or r["id"].split("|")[1]).split("-export")[0]
            verdict[text, r["key"], r["new"], r["after"]] = r["label"]
    known = idea_bench.verdicts()
    attempts = {}
    for run in runs:
        for f in sorted(run.glob("edits--*.jsonl")):
            text = f.stem.split("--")[2]
            for e in idea_bench.jsonl(f):
                if e["id"] in known:
                    verdict[text, e["key"], e["new"], e["after"]] = known[e["id"]]["verdict"]
        for f in sorted(run.glob("attempts--*.jsonl")):
            text = f.stem.split("--")[2]
            for a in idea_bench.jsonl(f):
                if a.get("gates") and a["kind"] in SWAPS:
                    attempts.setdefault((text, a["key"], a["new"], a["after"]), a)
    out = []
    for k, a in sorted(attempts.items(), key=lambda kv: str(kv[0])):
        if verdict.get(k) in ("good", "wrong", "borderline"):
            g = a["gates"]
            out.append({**a, "text": k[0], "label": verdict[k], "dict_ok": g["dict_sense"] is not False,
                        "collocation_ok": g["collocation"] is not False,
                        # the sentence-meaning and grammar checks stay in front of the model
                        "eligible": g["meaning"] and g["grammar"] is not False})
    return out


def pick_threshold(p: np.ndarray, y: np.ndarray, precision: float) -> float:
    """The lowest threshold whose precision on the training rows is at least `precision`."""
    for thr in sorted(set(p)):
        if y[p >= thr].mean() >= precision:
            return float(thr)
    return 1.0


def counts(sel: np.ndarray, data: list[dict]) -> str:
    c = [data[i]["label"] for i in np.flatnonzero(sel)]
    return f"{c.count('good'):4} good {c.count('wrong'):4} wrong {c.count('borderline'):3} borderline"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--labels", nargs="*", default=[], type=pathlib.Path)
    ap.add_argument("--precision", type=float, default=0.75)
    args = ap.parse_args()
    res = resources.load()
    data = rows([idea_bench.load_run(r) for r in args.runs], args.labels)
    x = np.array([acceptance.features(res, a) for a in data])
    y = np.array([a["label"] == "good" for a in data], float)
    text = np.array([a["text"] for a in data])
    fit_on = np.array([a["label"] != "borderline" for a in data])
    eligible = np.array([a["eligible"] for a in data])
    hand = np.array([a["accepted"] for a in data])
    out = idea_bench.OUT / "models"
    out.mkdir(parents=True, exist_ok=True)
    chosen = np.zeros(len(data), bool)
    for t in [tp.stem for tp in idea_bench.texts()]:
        train = fit_on & eligible & (text != t)
        model = acceptance.fit(x[train], y[train])
        p = np.array([acceptance.score(model, list(row)) for row in x])
        model["threshold"] = pick_threshold(p[train], y[train], args.precision)
        (out / f"{t}.json").write_text(json.dumps(model))
        test = (text == t) & eligible
        chosen |= test & (p >= model["threshold"])
    print(f"{len(data)} labelled swap attempts ({int(eligible.sum())} pass the meaning and grammar checks)")
    print(f"all eligible    {counts(eligible, data)}")
    print(f"hand gates      {counts(hand, data)}")
    print(f"model, held out {counts(chosen, data)}")


if __name__ == "__main__":
    main()
