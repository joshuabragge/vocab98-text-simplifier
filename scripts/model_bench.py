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
    opts = {"samples": 4, "candidates": "both", "gates": ""}
    if rest:
        for chunk in rest.split(","):
            key, _, value = chunk.partition("=")
            opts[key.strip()] = value.strip()
    return {
        "name": name,
        "samples": int(opts["samples"]),
        "candidates": opts["candidates"],
        "gates": ",".join(g for g in opts["gates"].split("+") if g) if opts["gates"] else "",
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
    ("base", 4, "both", ""),
    ("greedy", 0, "both", ""),
    ("replacements", 4, "replacements", ""),
    ("form", 4, "both", "form"),
    ("form-sense", 4, "both", "form,sense"),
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


def bench(args):
    if args.variant:
        variants = [parse_variant(s) for s in args.variant]
    else:
        variants = [
            {"name": n, "samples": s, "candidates": c, "gates": g}
            for n, s, c, g in DEFAULT_VARIANTS
        ]
    g = git()
    run_id = args.resume or f"{datetime.datetime.now():%Y-%m-%d-%H%M%S}-{g['commit']}"
    work = ROOT / "data" / "local" / "bench-models" / run_id
    work.mkdir(parents=True, exist_ok=True)
    texts, inputs = prepare(args, work)
    record = {
        "run": {
            "id": run_id,
            "date": datetime.datetime.now().isoformat(timespec="seconds"),
            "note": args.note,
            "git": g,
            "input": args.input,
            "samples": args.samples,
            "variants": variants,
        },
        "environment": environment(),
        "models": [],
        "results": {},
    }
    out_path = ROOT / "benchmarks" / "models" / f"{run_id}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    for spec in args.model:
        propose(spec, texts, inputs, work, args.samples)
        record["models"].append(
            {
                "slug": slug(spec),
                "spec": spec,
                "ollama": ollama_line(spec[7:]) if spec.startswith("ollama:") else "",
            }
        )
        s = slug(spec)
        record["results"][s] = {}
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


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p_run = sub.add_parser("run")
    p_run.add_argument("--model", action="append", required=True)
    p_run.add_argument("--texts", nargs="*")
    p_run.add_argument("--input", choices=["defaults", "original"], default="defaults")
    p_run.add_argument("--samples", type=int, default=4)
    p_run.add_argument("--variant", action="append")
    p_run.add_argument("--note", default="")
    p_run.add_argument("--resume", default=None)
    args = parser.parse_args(argv)
    bench(args)


if __name__ == "__main__":
    main()
