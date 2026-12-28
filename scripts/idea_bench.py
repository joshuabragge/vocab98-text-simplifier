"""Experiment harness: the statistics stage under several settings, counting
only the changes read as good.

    .venv/bin/python scripts/idea_bench.py run --variant base --variant odenet:extra_sources=odenet
    .venv/bin/python scripts/idea_bench.py judge RUN                    # changes with no verdict yet
    .venv/bin/python scripts/idea_bench.py import VERDICTS.jsonl        # {"id", "verdict"} lines
    .venv/bin/python scripts/idea_bench.py report RUN [RUN ...]

Six lab texts, the reader in data/de.json. A run lives in data/ideas/ (it
holds words); benchmarks/idea-judgements.json keeps verdicts by change id,
so a change is read once. LanguageTool must be on :8081.
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import pathlib
import time

from vocab98 import checks, paths, pipeline, readers, resources

ROOT = pathlib.Path(__file__).resolve().parent.parent
VERDICTS = ROOT / "benchmarks" / "idea-judgements.json"
OUT = paths.DATA / "ideas"


def change_id(text: str, e: dict) -> str:
    changes = sorted((int(k), v) for k, v in e["changes"].items())
    raw = json.dumps([text, e["sent"], e["key"], e["new"], changes], ensure_ascii=False)
    return hashlib.sha256(raw.encode()).hexdigest()[:16]


def jsonl(path: pathlib.Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def dump(path: pathlib.Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def verdicts() -> dict:
    return json.loads(VERDICTS.read_text()) if VERDICTS.exists() else {}


def parse_variant(spec: str) -> tuple[str, dict]:
    name, _, sets = spec.partition(":")
    out = {}
    for item in filter(None, sets.split(",")):
        k, v = item.split("=", 1)
        default = getattr(pipeline.Params(), k)
        out[k] = v.lower() in ("1", "true", "yes") if isinstance(default, bool) else type(default)(v)
    return name, out


def texts() -> list[pathlib.Path]:
    return sorted((paths.DATA / "texts").glob("*.txt"))


def paragraphs(path: pathlib.Path) -> list[str]:
    return [x for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def good_coverage(res, paras, reader, params, edits: list[dict]) -> float:
    """Core coverage with only these edits applied to the original text."""
    d = pipeline.Doc(res, pipeline.analyse(res, paras, params), reader, params)
    for e in edits:
        for i, new in e["changes"].items():
            d.repl[int(i)] = new
            if new:
                d.known_now[int(i)] = e["kind"] not in ("frequency", "learning")
    return d.coverage()


def run(args) -> None:
    res, checker = resources.load(), checks.Checker()
    reader = readers.load(res, str(paths.DATA / "de.json"), 3)
    out = OUT / (datetime.datetime.now().strftime("%m%d-%H%M%S") + f"-{args.label}")
    out.mkdir(parents=True)
    for spec in args.variant:
        name, sets = parse_variant(spec)
        for tp in texts():
            # "{text}" in a value: a per-text file (leave-one-text-out weights)
            own = {k: v.replace("{text}", tp.stem) if isinstance(v, str) else v for k, v in sets.items()}
            params = pipeline.Params(**own)
            t0 = time.time()
            r = pipeline.run(res, checker, paragraphs(tp), reader, params)
            stem = f"{name}--{tp.stem}"
            dump(out / f"edits--{stem}.jsonl", [{**e, "id": change_id(tp.stem, e)} for e in r.edits])
            dump(out / f"attempts--{stem}.jsonl", r.attempts)
            m = {"variant": name, "text": tp.stem, "sets": own, "before": r.metrics["coverage_before"],
                 "after": r.metrics["coverage_after"], "outcomes": r.metrics["lemma_outcomes"],
                 "seconds": round(time.time() - t0)}
            (out / f"metrics--{stem}.json").write_text(json.dumps(m), encoding="utf-8")
            print(f"{name:16} {tp.stem:34} {m['before']:.4f} → {m['after']:.4f}  edits {len(r.edits):3}  "
                  f"{m['seconds']:4}s", flush=True)
    print(f"run: {out}")


def load_run(name: str) -> pathlib.Path:
    p = pathlib.Path(name)
    return p if p.is_dir() else OUT / name


def variants(run_dir: pathlib.Path) -> dict[str, dict[str, list[dict]]]:
    out: dict = {}
    for f in sorted(run_dir.glob("edits--*.jsonl")):
        _, name, text = f.stem.split("--")
        out.setdefault(name, {})[text] = jsonl(f)
    return out


def judge(args) -> None:
    known, rows, seen = verdicts(), [], set()
    for name, by_text in variants(load_run(args.run)).items():
        for text, edits in by_text.items():
            for e in edits:
                if e["id"] not in known and e["id"] not in seen:
                    seen.add(e["id"])
                    rows.append({"id": e["id"], "variant": name, "text": text, "kind": e["kind"], "key": e["key"],
                                 "new": e["new"], "before": e["before"], "after": e["after"]})
    path = load_run(args.run) / "to-judge.jsonl"
    dump(path, rows)
    print(f"{len(rows)} changes to read: {path}")


def import_verdicts(args) -> None:
    known = verdicts()
    for r in jsonl(args.path):
        verdict = r.get("verdict") or r.get("label")
        if verdict not in ("good", "wrong", "borderline"):
            raise SystemExit(f"bad verdict {verdict!r} for {r.get('id')}")
        if "changes" in r:
            r["id"] = change_id(r["text"], r)
        known[r["id"]] = {"verdict": verdict, "by": args.by}
    VERDICTS.write_text(json.dumps(known, indent=1, sort_keys=True) + "\n")
    print(f"{len(known)} verdicts")


def report(args) -> None:
    res = resources.load()
    reader = readers.load(res, str(paths.DATA / "de.json"), 3)
    known = verdicts()
    base: dict = {}
    base_good: dict = {}
    for run_name in args.run:
        d = load_run(run_name)
        for name, by_text in variants(d).items():
            tot = {"edits": 0, "good": 0, "borderline": 0, "wrong": 0, "unjudged": 0,
                   "new_good": 0, "new_borderline": 0, "new_wrong": 0, "new_unjudged": 0, "gone_good": 0}
            cov, gains = {}, {}
            for tp in texts():
                if tp.stem not in by_text:
                    continue
                edits = by_text[tp.stem]
                m = json.loads((d / f"metrics--{name}--{tp.stem}.json").read_text())
                params = pipeline.Params(**m["sets"])
                label = lambda e: known.get(e["id"], {}).get("verdict", "unjudged")
                good = [e for e in edits if label(e) == "good"]
                cov[tp.stem] = good_coverage(res, paragraphs(tp), reader, params, good)
                if name == "base":
                    base[tp.stem], base_good[tp.stem] = edits, cov[tp.stem]
                old = {e["id"] for e in base.get(tp.stem, [])}
                for e in edits:
                    tot["edits"] += 1
                    tot[label(e)] += 1
                    if e["id"] not in old:
                        tot["new_" + label(e)] += 1
                ids = {e["id"] for e in edits}
                tot["gone_good"] += sum(1 for e in base.get(tp.stem, []) if e["id"] not in ids and label(e) == "good")
                gains[tp.stem] = 100 * (cov[tp.stem] - base_good.get(tp.stem, cov[tp.stem]))
            n = max(len(cov), 1)
            print(json.dumps({"variant": name, "texts": len(cov), "core_good": round(sum(cov.values()) / n, 5),
                              "gain_pts": round(sum(gains.values()) / n, 3),
                              "per_text": {k: round(v, 2) for k, v in gains.items()}, **tot}))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("run")
    s.add_argument("--variant", action="append", required=True)
    s.add_argument("--label", default="run")
    s.set_defaults(fn=run)
    s = sub.add_parser("judge")
    s.add_argument("run")
    s.set_defaults(fn=judge)
    s = sub.add_parser("import")
    s.add_argument("path", type=pathlib.Path)
    s.add_argument("--by", default="claude, by reading (unreviewed)")
    s.set_defaults(fn=import_verdicts)
    s = sub.add_parser("report")
    s.add_argument("run", nargs="+")
    s.set_defaults(fn=report)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
