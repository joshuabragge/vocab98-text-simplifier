"""Statistics plan WP0: read the gate logs of `scripts/lab.py` runs.

    .venv/bin/python scripts/gate_report.py same RUN_A RUN_B        # identical edits, outcomes and attempts?
    .venv/bin/python scripts/gate_report.py gates RUN               # per-gate verdicts (needs log_all_gates=true)
    .venv/bin/python scripts/gate_report.py diff BASE VARIANT       # edits only one of the two runs made
    .venv/bin/python scripts/gate_report.py sample RUN --per-reason 12   # rejected attempts to label
    .venv/bin/python scripts/gate_report.py labels LABELS.jsonl     # precision from a labelled file

RUN is a directory under data/runs/ (or its name). Prints counts only;
anything with words in it (edits to read, samples to label) is written
under data/labels/, which is git-ignored with the rest of data/: the
replacement words are words the reader knows.

A label file is JSON lines with at least {"id", "label"}; label is "good",
"wrong" or "borderline" (counted apart, not as good).
"""

from __future__ import annotations

import argparse
import collections
import json
import pathlib
import random
import sys

from vocab98 import paths

RUNS = paths.DATA / "runs"
LABELS = paths.DATA / "labels"
GATE_ORDER = ("meaning", "cognate_unconfirmed", "dict_sense", "meaning_span", "ngram",
              "collocation", "grammar", "agreement")
# switches as in the default Params; a run's own params come from its report.json
SWITCH = {"cognate_unconfirmed": "cognate_context", "dict_sense": "dict_check", "ngram": "ngram_check",
          "collocation": "collocation_check", "agreement": "agreement_check"}


def run_dir(name: str) -> pathlib.Path:
    p = pathlib.Path(name)
    return p if p.is_dir() else RUNS / name


def jsonl(path: pathlib.Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def stems(run: pathlib.Path) -> list[str]:
    return sorted(p.name.removeprefix("attempts-").removesuffix(".jsonl") for p in run.glob("attempts-*.jsonl"))


def edit_id(e: dict) -> tuple:
    return (e["kind"], e["key"], e["new"], e["before"], e["after"])


def attempt_id(a: dict) -> tuple:
    return (a["kind"], a["key"], a["new"], a["before"], a["after"], a["reason"])


def same(a: pathlib.Path, b: pathlib.Path) -> int:
    bad = 0
    for st in stems(a):
        ea, eb = jsonl(a / f"edits-{st}.jsonl"), jsonl(b / f"edits-{st}.jsonl")
        aa = [{k: v for k, v in x.items() if k != "gates"} for x in jsonl(a / f"attempts-{st}.jsonl")]
        ab = [{k: v for k, v in x.items() if k != "gates"} for x in jsonl(b / f"attempts-{st}.jsonl")]
        oa = (a / f"outcomes-{st}.json").read_text() if (a / f"outcomes-{st}.json").exists() else None
        ob = (b / f"outcomes-{st}.json").read_text() if (b / f"outcomes-{st}.json").exists() else None
        ma = (a / f"edits-{st}.md").read_text(encoding="utf-8")
        mb = (b / f"edits-{st}.md").read_text(encoding="utf-8")
        ok = ea == eb and aa == ab and oa == ob and ma == mb
        bad += not ok
        print(f"{st:50} edits {len(ea):3} vs {len(eb):3}  attempts {len(aa):3} vs {len(ab):3}  "
              f"{'identical' if ok else 'DIFFERENT'} (edits {ea == eb}, attempts {aa == ab}, "
              f"outcomes {oa == ob}, edits.md {ma == mb})")
    print("all identical" if not bad else f"{bad} differ")
    return bad


def params(run: pathlib.Path) -> dict:
    return json.loads((run / "report.json").read_text())["params"]


def enabled(p: dict, gate: str, kind: str) -> bool:
    if gate == "agreement":
        return kind == "llm" or p["agreement_check"] or (kind == "delete" and p.get("delete_guards", False))
    return p.get(SWITCH.get(gate, ""), True)


def gates(run: pathlib.Path) -> None:
    p = params(run)
    tot = collections.Counter()
    fails, sole, first = collections.Counter(), collections.Counter(), collections.Counter()
    multi = collections.Counter()
    for st in stems(run):
        for a in jsonl(run / f"attempts-{st}.jsonl"):
            g = a.get("gates")
            if a["kind"] == "revert":
                continue
            tot["attempts"] += 1
            if g is None:
                tot["no_gate_log"] += 1
                continue
            failed = [x for x in GATE_ORDER if g.get(x) is False]
            failed_on = [x for x in failed if enabled(p, x, a["kind"])]
            for x in failed:
                fails[x] += 1
            first[failed_on[0] if failed_on else "accepted"] += 1
            multi[len(failed_on)] += 1
            if len(failed_on) == 1:
                sole[failed_on[0]] += 1
            # a gate that is off but would have failed: what it would catch if switched on
            for x in failed:
                if not enabled(p, x, a["kind"]):
                    tot[f"off_gate_would_fail:{x}"] += 1
    print(f"{tot['attempts']} attempts ({tot['no_gate_log']} without a gate log)")
    print(f"{'gate':22} {'fails':>6} {'first':>6} {'only':>6}   (only = the one enabled gate failing: off → accepted)")
    for x in GATE_ORDER:
        print(f"{x:22} {fails[x]:6} {first[x]:6} {sole[x]:6}")
    print(f"{'accepted':22} {'':6} {first['accepted']:6}")
    print("enabled gates failed per attempt:", dict(sorted(multi.items())))
    for k, v in sorted(tot.items()):
        if k.startswith("off_gate"):
            print(f"{k}: {v}")


def diff(base: pathlib.Path, var: pathlib.Path, out: pathlib.Path | None) -> None:
    rows = []
    totals = collections.Counter()
    for st in stems(base):
        eb = {edit_id(e): e for e in jsonl(base / f"edits-{st}.jsonl")}
        ev = {edit_id(e): e for e in jsonl(var / f"edits-{st}.jsonl")}
        new = [ev[k] for k in ev if k not in eb]
        gone = [eb[k] for k in eb if k not in ev]
        kinds = collections.Counter(e["kind"] for e in new)
        print(f"{st:50} base {len(eb):3}  variant {len(ev):3}  new {len(new):3} {dict(kinds)}  gone {len(gone):3}")
        totals["base"] += len(eb)
        totals["variant"] += len(ev)
        totals["new"] += len(new)
        totals["gone"] += len(gone)
        for e in new:
            rows.append({"id": f"{var.name}|{st}|{len(rows)}", "text": st, "side": "new", **e})
        for e in gone:
            rows.append({"id": f"{var.name}|{st}|{len(rows)}", "text": st, "side": "gone", **e})
    print("total", dict(totals))
    if out:
        write(out, rows)


def sample(run: pathlib.Path, per_reason: int, seed: int, out: pathlib.Path | None) -> None:
    by = collections.defaultdict(list)
    for st in stems(run):
        for n, a in enumerate(jsonl(run / f"attempts-{st}.jsonl")):
            if a["accepted"] or a["kind"] == "revert":
                continue
            by[a["reason"]].append({"id": f"{run.name}|{st}|{n}", "text": st, **a})
    rng = random.Random(seed)
    rows = []
    print(f"{'first-failing gate':22} {'rejected':>8} {'sampled':>8}")
    for reason in sorted(by, key=lambda r: -len(by[r])):
        pool = by[reason]
        pick = pool if len(pool) <= per_reason else rng.sample(pool, per_reason)
        rows += pick
        print(f"{reason:22} {len(pool):8} {len(pick):8}")
    print(f"{'total':22} {sum(map(len, by.values())):8} {len(rows):8}")
    if out:
        write(out, rows)


def edits(run: pathlib.Path, out: pathlib.Path | None) -> None:
    rows = []
    for st in stems(run):
        for n, e in enumerate(jsonl(run / f"edits-{st}.jsonl")):
            rows.append({"id": f"{run.name}|{st}|{n}", "text": st, **e})
    print(f"{len(rows)} edits", dict(collections.Counter(e["kind"] for e in rows)))
    if out:
        write(out, rows)


def labels(path: pathlib.Path) -> None:
    rows = jsonl(path)
    by = collections.defaultdict(collections.Counter)
    for r in rows:
        group = r.get("reason") or r.get("kind")
        by[group][r["label"]] += 1
        by["all"][r["label"]] += 1
    print(f"{'group':22} {'good':>5} {'wrong':>5} {'border':>6} {'n':>4} {'good share':>10}")
    for g, c in sorted(by.items(), key=lambda kv: (kv[0] == "all", kv[0])):
        n = sum(c.values())
        print(f"{g:22} {c['good']:5} {c['wrong']:5} {c['borderline']:6} {n:4} {c['good'] / n:10.0%}")


def write(out: pathlib.Path, rows: list[dict]) -> None:
    out = out if out.is_absolute() else LABELS / out
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"wrote {len(rows)} rows to {out.relative_to(paths.DATA.parent) if out.is_relative_to(paths.DATA.parent) else out}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("same")
    s.add_argument("a")
    s.add_argument("b")
    s = sub.add_parser("gates")
    s.add_argument("run")
    s = sub.add_parser("diff")
    s.add_argument("base")
    s.add_argument("variant")
    s.add_argument("--out", type=pathlib.Path)
    s = sub.add_parser("sample")
    s.add_argument("run")
    s.add_argument("--per-reason", type=int, default=12)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--out", type=pathlib.Path)
    s = sub.add_parser("edits")
    s.add_argument("run")
    s.add_argument("--out", type=pathlib.Path)
    s = sub.add_parser("labels")
    s.add_argument("path", type=pathlib.Path)
    a = ap.parse_args()
    if a.cmd == "same":
        return 1 if same(run_dir(a.a), run_dir(a.b)) else 0
    if a.cmd == "gates":
        gates(run_dir(a.run))
    elif a.cmd == "diff":
        diff(run_dir(a.base), run_dir(a.variant), a.out)
    elif a.cmd == "sample":
        sample(run_dir(a.run), a.per_reason, a.seed, a.out)
    elif a.cmd == "edits":
        edits(run_dir(a.run), a.out)
    else:
        labels(a.path if a.path.is_absolute() or a.path.exists() else LABELS / a.path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
