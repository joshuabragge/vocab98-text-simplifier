"""Run the standard benchmark and record it in benchmarks/runs/ (committed),
then regenerate docs/metrics.md from every recorded run.

    .venv/bin/python scripts/benchmark.py --suite quick              # counting only, ~1 min
    .venv/bin/python scripts/benchmark.py --suite standard --note "…" # + statistics + on-device stack, ~20 min
    .venv/bin/python scripts/benchmark.py --report                   # only regenerate docs/metrics.md

Suites (each includes the one before):

- quick: starting core and full coverage, six texts × simulated A2/B1/B2
  readers (+ the maintainer's export if data/de.json exists). Measures the
  counting rules only.
- standard: + the gates on the gold set (scripts/gold_eval.py) + the statistics stage (scripts/lab.py: six texts × simulated
  B1 and the maintainer) + the on-device stack (scripts/local_pipeline.py:
  Deutsche Bahn and Energiewende, maintainer, or B1 without an export).
  Needs LanguageTool on :8081; the stack needs the Apple Translation bridge.

A run records the git commit (and whether the tree was dirty), the
hardware, OS, Python and package versions, the data and model files, every
default parameter, and the results: numbers only, never words, so a run
made with a private vocabulary can be committed. Human verdicts ("good on
reading") go into benchmarks/readings.json under the run's id, by hand,
after reading the changes the run made (data/local/bench-<id>-*/accepted.json).

Timings depend on the machine and on what else runs: the report compares a
run's times only with earlier runs on the same hardware, and a benchmark
should run with nothing else using the CPU or GPU.
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime
import hashlib
import importlib.metadata as md
import json
import pathlib
import platform
import subprocess
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parent.parent
RUNS = ROOT / "benchmarks" / "runs"
READINGS = ROOT / "benchmarks" / "readings.json"
METRICS = ROOT / "docs" / "metrics.md"
STACK_TEXTS = ["wiki-deutsche_bahn", "wiki-energiewende_in_deutschland"]
PACKAGES = ["spacy", "de-core-news-lg", "torch", "transformers", "ctranslate2", "sentence-transformers", "numpy"]


def sh(*cmd: str) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=30).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def sha256(path: pathlib.Path) -> str | None:
    if not path.exists():
        return None
    h = hashlib.sha256()
    files = sorted(p for p in path.rglob("*") if p.is_file()) if path.is_dir() else [path]
    for f in files:
        h.update(f.read_bytes())
    return h.hexdigest()[:16]


def environment() -> dict:
    from vocab98 import paths

    hw = {"machine": platform.machine(), "cpu": sh("sysctl", "-n", "machdep.cpu.brand_string") or platform.processor(),
          "cores": sh("sysctl", "-n", "hw.ncpu"),
          "memory_gb": round(int(sh("sysctl", "-n", "hw.memsize") or 0) / 2**30) or None}
    for line in sh("system_profiler", "SPHardwareDataType").splitlines():
        if "Model Name" in line or "Model Identifier" in line:
            k, v = line.strip().split(":", 1)
            hw[k.strip().lower().replace(" ", "_")] = v.strip()
    pkgs = {}
    for p in PACKAGES:
        try:
            pkgs[p] = md.version(p)
        except md.PackageNotFoundError:
            pkgs[p] = None
    d = paths.DATA
    return {
        "hardware": hw,
        "os": f"{platform.system()} {sh('sw_vers', '-productVersion') or platform.release()}",
        "python": platform.python_version(),
        "packages": pkgs,
        "languagetool": sh("brew", "list", "--versions", "languagetool") or None,
        "data": {name: sha256(d / rel) for name, rel in [
            ("frequency_pack", "packs/freq-de.tsv.gz"), ("morphology", "morph-de.json.gz"),
            ("ngram_model", "ngram-de/meta.json"), ("general_zipf", "general-zipf.json.gz"),
            ("texts", "texts"), ("paraphraser_fp32", "ct2-fp32/opus-mt-en-de/config.json")]},
    }


def git() -> dict:
    return {"commit": sh("git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"),
            "dirty": bool(sh("git", "-C", str(ROOT), "status", "--porcelain", "--untracked-files=no"))}


def counting(readers_spec: list[str]) -> dict:
    from vocab98 import paths, pipeline, readers, resources

    res = resources.load()
    p = pipeline.Params()
    out = {}
    for spec in readers_spec:
        reader = readers.load(res, spec)
        name = "maintainer" if spec.endswith(".json") else spec
        out[name] = {}
        for f in sorted((paths.DATA / "texts").glob("*.txt")):
            paras = [ln for ln in f.read_text(encoding="utf-8").splitlines() if ln.strip()]
            d = pipeline.Doc(res, pipeline.analyse(res, paras, p), reader, p)
            out[name][f.stem] = {"core": round(d.coverage(), 4), "full": round(d.coverage_full(), 4),
                                 "counted": len(d.counted())}
    return out


STAT_FIELDS = ["coverage_before", "coverage_after", "coverage_full_before", "coverage_full_after",
               "glosses_needed_gloss_only", "glosses_needed_after", "learning_glosses", "protected_tokens",
               "tokens_counted", "tokens_after", "changed_share", "value_left_unknown", "value_edited"]


def statistics(run_id: str, vocab: pathlib.Path | None, sets: list[str]) -> dict:
    cmd = [sys.executable, str(ROOT / "scripts" / "lab.py"), "--readers", "B1", "--label", f"bench-{run_id}"]
    if vocab:
        cmd += ["--vocab", str(vocab)]
    for item in sets:
        cmd += ["--set", item]
    t = time.time()
    subprocess.run(cmd, cwd=ROOT, check=True, capture_output=True)
    seconds = round(time.time() - t)
    report = json.loads(sorted((ROOT / "data" / "runs").glob(f"*-bench-{run_id}"))[-1].joinpath("report.json")
                        .read_text())
    out: dict = {"seconds": seconds}
    for r in report["runs"]:
        reader = "maintainer" if r["reader"].startswith("export") else r["reader"].removeprefix("sim-")
        row = {k: r.get(k) for k in STAT_FIELDS}
        row["edits"] = r.get("edits", {})
        out.setdefault(reader, {})[r["text"]] = row
    return out


def on_device(run_id: str, reader: str | None, sets: list[str]) -> dict:
    out = {}
    for text in STACK_TEXTS:
        dest = ROOT / "data" / "local" / f"bench-{run_id}-{text}"
        cmd = [sys.executable, str(ROOT / "scripts" / "local_pipeline.py"), f"data/texts/{text}.txt", "--out", str(dest)]
        if reader:
            cmd += ["--reader", reader]
        for item in sets:
            cmd += ["--set", item]
        subprocess.run(cmd, cwd=ROOT, check=True, capture_output=True)
        s = json.loads((dest / "summary.json").read_text())
        secs = s["seconds"]
        out[text] = {"core": s["core"], "full": s["full"], "statistics_edits": s["statistics_edits"],
                     "sentences_changed": s["round_trip_sentences"], "settings": s["settings"],
                     "funnel": s["funnel"],
                     "seconds": {"total": secs.get("total"), "statistics": secs.get("1 statistics (whole stage)"),
                                 "round_trip": secs.get("2 round trip (whole stage)"),
                                 "load": round(sum(v for k, v in secs.items() if k.startswith("0 ")), 1)}}
    return out


def gold(run_id: str) -> dict:
    """The gates on the hand-labelled gold set (scripts/gold_eval.py): wrong
    changes caught and good changes passed. Counts and ids only."""
    out_json = ROOT / "data" / f"gold-{run_id}.json"
    subprocess.run([sys.executable, str(ROOT / "scripts" / "gold_eval.py"), "--out", str(out_json)],
                   cwd=ROOT, check=True, capture_output=True)
    rows = json.loads(out_json.read_text())
    wrong = [r for r in rows if r["verdict"] == "wrong"]
    good = [r for r in rows if r["verdict"] == "good"]
    return {"pairs": len(rows), "wrong": len(wrong), "wrong_caught": sum(1 for r in wrong if r["rejected_by"]),
            "good": len(good), "good_passed": sum(1 for r in good if not r["rejected_by"]),
            "wrong_missed": [r["id"] for r in wrong if not r["rejected_by"]],
            "good_rejected": [r["id"] for r in good if r["rejected_by"]]}


# -- report ------------------------------------------------------------------------

def _mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def _pct(x, digits=1):
    return "—" if x is None else f"{100 * x:.{digits}f}%"


def _hw(run):
    h = run["environment"]["hardware"]
    return f"{h.get('model_name', '?')} {h.get('cpu', '')}, {h.get('memory_gb', '?')} GB".strip()


def report() -> None:
    runs = [json.loads(p.read_text()) for p in sorted(RUNS.glob("*.json"))]
    readings = json.loads(READINGS.read_text()) if READINGS.exists() else {}
    lines = ["# Metrics", "",
             "Generated by `scripts/benchmark.py` from `benchmarks/runs/*.json`; don't edit by hand.",
             "Human verdicts come from `benchmarks/readings.json`. How to run, what each suite measures and",
             "how to compare runs: see the end of this page. Design and reasoning: `design.md`; every",
             "switch and its measured effect: `tradeoffs.md`.", ""]
    if not runs:
        METRICS.write_text("\n".join(lines + ["No runs recorded yet."]) + "\n")
        return

    lines += ["## History", "",
              "One row per run, newest first. Core coverage is the share of counted words the reader knows "
              "(names, numbers and rare terms set aside). Statistics: mean core coverage after the "
              "statistics stage over six texts. On-device: the full stack on two articles "
              "(maintainer's vocabulary when available). Times compare only within the same hardware.", "",
              "| Run | Commit | Suite | Note | Start, B1 | Statistics, B1 | Statistics, maintainer "
              "| On-device DB | On-device EW | Good on reading | Gold: wrong caught / good passed "
              "| Time DB / EW | Hardware |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for run in reversed(runs):
        res, rid = run["results"], run["run"]["id"]
        start = _mean([v["core"] for v in res.get("counting", {}).get("B1", {}).values()])
        st = res.get("statistics", {})
        sb1 = _mean([v["coverage_after"] for v in st.get("B1", {}).values()])
        smt = _mean([v["coverage_after"] for v in st.get("maintainer", {}).values()])
        od = res.get("on_device", {})

        def cell(text, od=od):
            r = od.get(text)
            return "—" if not r else f"{_pct(r['core']['start'])} → {_pct(r['core']['after_round_trip'])}, " \
                                     f"{r['sentences_changed']} sent."
        times = " / ".join(f"{od[t]['seconds']['total']:.0f} s" for t in STACK_TEXTS if t in od) or "—"
        good = "; ".join(f"{k}: {v}" for k, v in readings.get(rid, {}).items()) or "—"
        commit = run["run"]["git"]["commit"] + ("+" if run["run"]["git"]["dirty"] else "")
        g = res.get("gold")
        gold_cell = f"{g['wrong_caught']}/{g['wrong']} / {g['good_passed']}/{g['good']}" if g else "—"
        lines.append(f"| {rid} | `{commit}` | {run['run']['suite']} | {run['run'].get('note', '')} | {_pct(start)} "
                     f"| {_pct(sb1)} | {_pct(smt)} | {cell(STACK_TEXTS[0])} | {cell(STACK_TEXTS[1])} | {good} "
                     f"| {gold_cell} | {times} | {_hw(run)} |")

    latest = runs[-1]
    prev = next((r for r in reversed(runs[:-1]) if r["run"]["suite"] == latest["run"]["suite"]), None)
    lines += ["", f"## Latest run: {latest['run']['id']}", ""]
    if prev:
        lines += [f"Compared with {prev['run']['id']} (same suite). Δ in points of core coverage.", ""]
    cnt = latest["results"].get("counting", {})
    if cnt:
        names = sorted(next(iter(cnt.values())))
        lines += ["**Starting core coverage** (counting rules only)", "",
                  "| Reader | " + " | ".join(n.replace("wiki-", "").replace("fiction-", "") for n in names) + " |",
                  "|---|" + "---|" * len(names)]
        for reader, texts in cnt.items():
            cells = []
            for n in names:
                v = texts[n]["core"]
                pv = prev and prev["results"].get("counting", {}).get(reader, {}).get(n, {}).get("core")
                cells.append(_pct(v) + (f" ({100 * (v - pv):+.1f})" if pv is not None and abs(v - pv) >= 0.0005 else ""))
            lines.append(f"| {reader} | " + " | ".join(cells) + " |")
        lines.append("")
    st = latest["results"].get("statistics", {})
    if st:
        lines += [f"**Statistics stage** ({st.get('seconds', '?')} s for all runs): core coverage before → after, "
                  "edits, glosses still needed for 98%", "",
                  "| Reader | Text | Core | Edits | Glosses for 98% | Δ after vs previous |", "|---|---|---|---|---|---|"]
        for reader, texts in st.items():
            if reader == "seconds":
                continue
            for text, r in texts.items():
                pv = prev and prev["results"].get("statistics", {}).get(reader, {}).get(text, {}).get("coverage_after")
                d = f"{100 * (r['coverage_after'] - pv):+.1f}" if pv is not None else "—"
                lines.append(f"| {reader} | {text} | {_pct(r['coverage_before'])} → {_pct(r['coverage_after'])} "
                             f"| {sum(r['edits'].values())} | {r['glosses_needed_after']} | {d} |")
        lines.append("")
    od = latest["results"].get("on_device", {})
    if od:
        lines += ["**On-device stack** (statistics → round trip)", "",
                  "| Text | Start | After statistics | After round trip | Sentences | Total s | Statistics s "
                  "| Round trip s | Load s |", "|---|---|---|---|---|---|---|---|---|"]
        for text, r in od.items():
            c, s = r["core"], r["seconds"]
            lines.append(f"| {text} | {_pct(c['start'])} | {_pct(c['after_statistics'])} | "
                         f"{_pct(c['after_round_trip'])} | {r['sentences_changed']} | {s['total']} | {s['statistics']} "
                         f"| {s['round_trip']} | {s['load']} |")
        lines.append("")
    env = latest["environment"]
    lines += ["**Environment**", "",
              f"- Hardware: {_hw(latest)}, {env['hardware'].get('cores')} cores ({env['hardware'].get('machine')})",
              f"- OS {env['os']}, Python {env['python']}, LanguageTool {env.get('languagetool') or '?'}",
              "- Packages: " + ", ".join(f"{k} {v}" for k, v in env["packages"].items() if v),
              "- Data and model fingerprints (sha256, 16 hex): "
              + ", ".join(f"{k} `{v}`" for k, v in env["data"].items() if v), ""]

    lines += ["## How to use this page", "",
              "- **Run:** `make benchmark` (standard suite, ~20 min; LanguageTool running, nothing else on the "
              "CPU/GPU) or `make benchmark-quick` (counting only). Commit the new file in `benchmarks/runs/` "
              "with the change it measures.",
              "- **Read:** open `data/local/bench-<run>-*/accepted.json` and the lab's `edits-*.md`, then record "
              "verdicts in `benchmarks/readings.json` (`{\"<run id>\": {\"DB\": \"11/11\", \"EW\": \"3/4\"}}`) and "
              "rerun `scripts/benchmark.py --report`. Coverage without a reading isn't a result: a wrong swap "
              "that raises coverage is a regression.",
              "- **Compare:** a row is comparable with another when the suite and the data fingerprints match; "
              "times only on the same hardware. A dirty tree (`+` after the commit) means uncommitted code.",
              "- **What's not here:** the model paths (Apple, Ollama, cloud) aren't in the standard suite; their "
              "one-off results are in `design.md` §17–24.", ""]
    METRICS.write_text("\n".join(lines) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", choices=["quick", "standard"], default="standard")
    ap.add_argument("--note", default="", help="what this run measures (e.g. the PR it belongs to)")
    ap.add_argument("--report", action="store_true", help="only regenerate docs/metrics.md")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                    help="override a pipeline.Params setting in the statistics stages, repeatable "
                    "(round_trip_ban also reaches the on-device round trip; counting and gold "
                    "results always use the defaults)")
    args = ap.parse_args()
    RUNS.mkdir(parents=True, exist_ok=True)
    if not args.report:
        from lab import parse_set

        from vocab98 import paths, pipeline

        now = datetime.datetime.now()
        g = git()
        run_id = f"{now:%Y-%m-%d-%H%M%S}-{g['commit']}"
        vocab = paths.DATA / "de.json"
        vocab = vocab if vocab.exists() else None
        t0 = time.time()
        results: dict = {"counting": counting(["A2", "B1", "B2"] + ([str(vocab)] if vocab else []))}
        if args.suite == "standard":
            results["statistics"] = statistics(run_id, vocab, args.set)
            results["on_device"] = on_device(run_id, None if vocab else "B1", args.set)
            results["gold"] = gold(run_id)
        record = {"run": {"id": run_id, "date": now.isoformat(timespec="seconds"), "suite": args.suite,
                          "note": args.note, "git": g, "seconds": round(time.time() - t0)},
                  "environment": environment(),
                  "params": {k: (list(v) if isinstance(v, tuple) else v)
                             for k, v in dataclasses.asdict(pipeline.Params(**parse_set(args.set))).items()},
                  "results": results}
        (RUNS / f"{run_id}.json").write_text(json.dumps(record, indent=1, ensure_ascii=False) + "\n")
        print(f"recorded benchmarks/runs/{run_id}.json")
    report()
    print(f"wrote {METRICS.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
