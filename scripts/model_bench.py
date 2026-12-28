"""Benchmark model variants against the lab texts."""

import argparse
import datetime
import hashlib
import json
import pathlib
import subprocess
import sys
import time
import urllib.request

from benchmark import environment, git

ROOT = pathlib.Path(__file__).resolve().parent.parent


def slug(spec):
    """Return the spec with unsafe characters replaced by '_'."""
    return "".join(ch if (ch.isalnum() or ch in ".-") else "_" for ch in spec)


def change_id(before, after):
    """Return a short id identifying a before/after pair of texts."""
    return hashlib.sha256((before + "\n" + after).encode()).hexdigest()[:16]


def parse_variant(text):
    """Parse 'NAME:key=value,...' into a variant dict."""
    name, _, rest = text.partition(":")
    opts = {"samples": 4, "candidates": "both", "gates": "", "entail": 0.5}
    if rest:
        for chunk in rest.split(","):
            key, _, value = chunk.partition("=")
            opts[key.strip()] = value.strip()
    return {
        "name": name,
        "samples": int(opts["samples"]),
        "candidates": opts["candidates"],
        "gates": ",".join(g for g in opts["gates"].split("+") if g) if opts["gates"] else "",
        "entail": float(opts["entail"]),
    }


def run(cmd, log_path):
    """Run cmd in ROOT, logging to log_path; return wall seconds or die."""
    start = time.monotonic()
    with open(log_path, "w") as log:
        proc = subprocess.run(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
    seconds = time.monotonic() - start
    if proc.returncode != 0:
        lines = pathlib.Path(log_path).read_text(errors="replace").splitlines()
        print(f"command failed ({proc.returncode}): {' '.join(map(str, cmd))}")
        for line in lines[-20:]:
            print(line)
        raise SystemExit(1)
    return seconds


DEFAULT_VARIANTS = [
    {"name": "base", "samples": 4, "candidates": "both", "gates": "", "entail": 0.5},
    {"name": "greedy", "samples": 0, "candidates": "both", "gates": "", "entail": 0.5},
    {"name": "replacements", "samples": 4, "candidates": "replacements", "gates": "", "entail": 0.5},
    {"name": "form", "samples": 4, "candidates": "both", "gates": "form", "entail": 0.5},
    {"name": "form-sense", "samples": 4, "candidates": "both", "gates": "form,sense", "entail": 0.5},
    {"name": "strict8", "samples": 4, "candidates": "both", "gates": "form", "entail": 0.8},
    {"name": "strict9", "samples": 4, "candidates": "both", "gates": "form", "entail": 0.9},
]


def ollama_line(name):
    """Return the line of 'ollama list' output starting with name, else ''."""
    proc = subprocess.run(["ollama", "list"], capture_output=True, text=True)
    for line in proc.stdout.splitlines():
        if line.startswith(name):
            return line
    return ""


def propose(spec, texts, inputs, work, samples):
    """Run the propose phase for each text under work/slug(spec)/text."""
    for text in texts:
        d = work / slug(spec) / text
        d.mkdir(parents=True, exist_ok=True)
        if not (d / "proposals.json").exists():
            seconds = run(
                [
                    sys.executable,
                    "scripts/apple_sentence.py",
                    str(inputs[text]),
                    "--llm",
                    spec,
                    "--phase",
                    "propose",
                    "--proposals",
                    str(d / "proposals.json"),
                    "--samples",
                    str(samples),
                    "--out",
                    str(d),
                ],
                d / "propose.log",
            )
            (d / "propose_seconds").write_text(str(seconds))
    if spec.startswith("ollama:"):
        subprocess.run(["ollama", "stop", spec[7:]], check=False)


def prepare(args, work):
    """Check LanguageTool, resolve texts and input paths."""
    try:
        urllib.request.urlopen("http://localhost:8081/v2/languages", timeout=5)
    except OSError:
        raise SystemExit("LanguageTool is not running on :8081") from None
    texts = args.texts or sorted(
        p.stem for p in (ROOT / "data" / "texts").glob("*.txt")
    )
    inputs = {}
    for text in texts:
        src = ROOT / "data" / "texts" / (text + ".txt")
        if args.input == "defaults":
            d = work / "defaults" / text
            d.mkdir(parents=True, exist_ok=True)
            if not (d / "final.txt").exists():
                run(
                    [sys.executable, "scripts/local_pipeline.py", str(src), "--out", str(d)],
                    d / "run.log",
                )
            inputs[text] = d / "final.txt"
        else:
            inputs[text] = src
    return texts, inputs


def check_one(spec, text, src, work, v):
    """Run the check phase for one spec/text/variant; return metrics only."""
    base = work / slug(spec) / text
    out = base / v["name"]
    out.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        "scripts/apple_sentence.py",
        str(src),
        "--llm",
        spec,
        "--phase",
        "check",
        "--proposals",
        str(base / "proposals.json"),
        "--samples",
        str(v["samples"]),
        "--candidates",
        v["candidates"],
        "--extra-gates",
        v["gates"],
        "--entail-min",
        str(v.get("entail", 0.5)),
        "--out",
        str(out),
    ]
    seconds = run(cmd, out / "check.log")
    summary = json.loads((out / "summary.json").read_text())
    accepted = json.loads((out / "accepted.json").read_text())
    proposals = json.loads((base / "proposals.json").read_text())
    return {
        "core": summary["core"],
        "full": summary["full"],
        "changes": len(accepted),
        "funnel": summary["funnel"],
        "check_seconds": round(seconds),
        "propose_seconds": round(float((base / "propose_seconds").read_text())),
        "empty_answers": sum(1 for p in proposals if not p["answers"]),
        "change_ids": [change_id(a["before"], a["after"]) for a in accepted],
    }


def roundtrip_one(spec, text, work):
    """Run one roundtrip spec/text; return metrics only."""
    out = work / slug(spec) / text / "roundtrip"
    out.mkdir(parents=True, exist_ok=True)
    if (out / "summary.json").exists():
        seconds = 0.0
    else:
        cmd = [
            sys.executable,
            "scripts/local_pipeline.py",
            str(ROOT / "data" / "texts" / (text + ".txt")),
            "--out",
            str(out),
        ]
        if spec.startswith("ollama:"):
            cmd += ["--generator", spec]
        seconds = run(cmd, out / "run.log")
    summary = json.loads((out / "summary.json").read_text())
    accepted = json.loads((out / "accepted.json").read_text())
    return {
        "core": [summary["core"]["after_statistics"], summary["core"]["after_round_trip"]],
        "full": [summary["full"]["after_statistics"], summary["full"]["after_round_trip"]],
        "changes": len(accepted),
        "funnel": summary["funnel"],
        "check_seconds": round(seconds),
        "propose_seconds": 0,
        "empty_answers": 0,
        "change_ids": [change_id(a["before"], a["after"]) for a in accepted],
    }


def bench(args):
    if args.variant:
        variants = [parse_variant(s) for s in args.variant]
    else:
        variants = [dict(v) for v in DEFAULT_VARIANTS]
    g = git()
    run_id = args.resume or f"{datetime.datetime.now():%Y-%m-%d-%H%M%S}-{g['commit']}"
    work = ROOT / "data" / "local" / "bench-models" / run_id
    work.mkdir(parents=True, exist_ok=True)
    roundtrip = args.mode == "roundtrip"
    if roundtrip:
        args.input = "original"  # skip prepare()'s defaults step
        variants = [{"name": "roundtrip"}]
        run_input = "statistics"
        samples = None
    else:
        run_input = args.input
        samples = args.samples
    texts, inputs = prepare(args, work)
    record = {
        "run": {
            "id": run_id,
            "date": datetime.datetime.now().isoformat(timespec="seconds"),
            "note": args.note,
            "git": g,
            "mode": args.mode,
            "input": run_input,
            "samples": samples,
            "variants": variants,
        },
        "environment": environment(),
        "models": [],
        "results": {},
    }
    out_path = ROOT / "benchmarks" / "models" / f"{run_id}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    for spec in args.model:
        record["models"].append(
            {
                "slug": slug(spec),
                "spec": spec,
                "ollama": ollama_line(spec[7:]) if spec.startswith("ollama:") else "",
            }
        )
        s = slug(spec)
        record["results"][s] = {}
        if roundtrip:
            record["results"][s]["roundtrip"] = {}
            for text in texts:
                print(f"{s}/roundtrip/{text}", flush=True)
                record["results"][s]["roundtrip"][text] = roundtrip_one(spec, text, work)
                out_path.write_text(json.dumps(record, indent=1))
            continue
        propose(spec, texts, inputs, work, args.samples)
        for v in variants:
            record["results"][s][v["name"]] = {}
            for text in texts:
                print(f"{s}/{v['name']}/{text}", flush=True)
                record["results"][s][v["name"]][text] = check_one(
                    spec, text, inputs[text], work, v
                )
                out_path.write_text(json.dumps(record, indent=1))
    out_path.write_text(json.dumps(record, indent=1))
    print(out_path)


def judge(args):
    """Collect unjudged changes for review, or import reviewed verdicts."""
    work = ROOT / "data" / "local" / "bench-models" / args.run_id
    seen = {}
    for path in sorted(work.glob("*/*/*/accepted.json")):
        if path.parent.parent.parent.name == "defaults":
            continue
        for a in json.loads(path.read_text()):
            cid = change_id(a["before"], a["after"])
            if cid not in seen:
                seen[cid] = {"id": cid, "text": path.parts[-3], "before": a["before"], "after": a["after"], "verdict": ""}
    judgements_path = ROOT / "benchmarks" / "model-judgements.json"
    judgements = json.loads(judgements_path.read_text()) if judgements_path.exists() else {}
    if args.import_file:
        rows = [json.loads(line) for line in pathlib.Path(args.import_file).read_text().splitlines() if line.strip()]
        valid = {"good", "wrong", "borderline"}
        merged = False
        for row in rows:
            verdict = (row.get("verdict") or "").strip()
            if verdict and verdict not in valid:
                raise SystemExit(f"invalid verdict {verdict!r} for change {row.get('id')}")
            if verdict:
                judgements[row["id"]] = {"verdict": verdict, "by": args.by}
                merged = True
        if merged:
            judgements_path.write_text(json.dumps(judgements, indent=1, sort_keys=True))
        score(args.run_id)
    else:
        todo = [row for row in seen.values() if row["id"] not in judgements]
        out = work / "to-judge.jsonl"
        out.write_text("".join(json.dumps(row) + "\n" for row in todo))
        print(f"{len(todo)} changes to judge: {out}")


def score(run_id):
    """Add judged/core_good fields to a benchmark record from the verdicts."""
    from vocab98 import readers, resources
    from vocab98.article import Article

    res = resources.load()
    reader = readers.load(res, None)
    work = ROOT / "data" / "local" / "bench-models" / run_id
    judgements = json.loads((ROOT / "benchmarks" / "model-judgements.json").read_text())
    path = ROOT / "benchmarks" / "models" / f"{run_id}.json"
    record = json.loads(path.read_text())
    input_defaults = record["run"]["input"] == "defaults"
    input_stats = record["run"]["input"] == "statistics"
    cache = {}
    for slug_, variants in record["results"].items():
        for variant, texts in variants.items():
            for text, entry in texts.items():
                counts = {"good": 0, "borderline": 0, "wrong": 0, "unjudged": 0}
                for cid in entry["change_ids"]:
                    counts[judgements.get(cid, {}).get("verdict", "unjudged")] += 1
                entry["judged"] = counts
                if input_stats:
                    src = work / slug_ / text / variant / "stats.txt"
                elif input_defaults:
                    src = work / "defaults" / text / "final.txt"
                else:
                    src = ROOT / "data" / "texts" / (text + ".txt")
                if src not in cache:
                    cache[src] = [line for line in src.read_text().splitlines() if line.strip()]
                art = Article(res, reader, cache[src])   # fresh: the edits below must not leak between variants
                for a in json.loads((work / slug_ / text / variant / "accepted.json").read_text()):
                    if judgements.get(change_id(a["before"], a["after"]), {}).get("verdict") == "good":
                        ss = art.sents[a["para"] - 1]
                        if a["before"] in ss:
                            ss[ss.index(a["before"])] = a["after"]
                entry["core_good"] = round(art.doc().coverage(), 4)
    path.write_text(json.dumps(record, indent=1))


def report(args):
    """Write a markdown table of all model benchmark runs."""
    runs = []
    for path in (ROOT / "benchmarks" / "models").glob("*.json"):
        record = json.loads(path.read_text())
        runs.append((record["run"]["date"], path, record))
    runs.sort(key=lambda item: (item[0], item[1].name), reverse=True)
    header = "| run | model | variant | texts | core before | core after | core_good | changes | good/borderline/wrong/unjudged | seconds | input | note |"
    lines = [
        "Generated by scripts/model_bench.py report.",
        "",
        header,
        "|" + "---|" * 12,
    ]
    for _date, path, record in runs:
        for slug_, variants in record["results"].items():
            for variant, texts in variants.items():
                n = len(texts)
                core_before = core_after = 0.0
                changes = secs = 0
                judged_total = core_good_total = scored = 0
                good = borderline = wrong = unjudged = 0
                for entry in texts.values():
                    core_before += entry["core"][0]
                    core_after += entry["core"][1]
                    changes += entry["changes"]
                    secs += entry["propose_seconds"] + entry["check_seconds"]
                    if "core_good" in entry:
                        core_good_total += entry["core_good"]
                        scored += 1
                    judged = entry.get("judged")
                    if judged:
                        judged_total += 1
                        good += judged["good"]
                        borderline += judged["borderline"]
                        wrong += judged["wrong"]
                        unjudged += judged["unjudged"]
                if judged_total:
                    judged = f"{good}/{borderline}/{wrong}/{unjudged}"
                else:
                    judged = "-"
                lines.append(
                    "| {} | {} | {} | {} | {:.4f} | {:.4f} | {} | {} | {} | {} | {} | {} |".format(
                        path.stem,
                        slug_,
                        variant,
                        n,
                        core_before / n,
                        core_after / n,
                        f"{core_good_total / n:.4f}" if scored == n and not unjudged else "-",
                        changes,
                        judged,
                        secs,
                        record["run"]["input"],
                        record["run"].get("note", ""),
                    )
                )
    out = pathlib.Path(args.out)
    out.write_text("\n".join(lines) + "\n")
    print(out)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p_run = sub.add_parser("run")
    p_run.add_argument("--model", action="append", required=True)
    p_run.add_argument("--mode", choices=["rewrite", "roundtrip"], default="rewrite")
    p_run.add_argument("--texts", nargs="*")
    p_run.add_argument("--input", choices=["defaults", "original"], default="defaults")
    p_run.add_argument("--samples", type=int, default=4)
    p_run.add_argument("--variant", action="append")
    p_run.add_argument("--note", default="")
    p_run.add_argument("--resume", default=None)
    p_judge = sub.add_parser("judge")
    p_judge.add_argument("run_id")
    p_judge.add_argument("--import", dest="import_file", default=None)
    p_judge.add_argument("--by", default="unreviewed")
    p_report = sub.add_parser("report")
    p_report.add_argument("--out", default=str(ROOT / "docs" / "models.md"))
    args = parser.parse_args(argv)
    if args.command == "run":
        bench(args)
    elif args.command == "judge":
        judge(args)
    else:
        report(args)


if __name__ == "__main__":
    main()
