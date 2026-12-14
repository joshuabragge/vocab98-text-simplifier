"""Review a rewrite against its original: facts, claims, grammar (spec §18).

The swap-level meaning check (English cosine) can't judge a rewrite: a good
paraphrase changes the whole wording (false alarms), and a changed fact
barely moves a paragraph's embedding (misses). This asks instead: are the
same facts there, and nothing extra? All local, no generative model.

1. Fact inventory (deterministic): names, numbers, number+unit pairs and
   quoted terms of the original must appear in the rewrite; names and
   numbers new in the rewrite are reported as additions.
2. Claims (NLI): every sentence, translated to English (opus-mt-de-en), is
   checked both ways with a local NLI classifier (DeBERTa-v3-large trained
   on MNLI/FEVER/ANLI/LingNLI/WANLI; it labels, it can't write):
   - original sentence ⇐ rewrite paragraph: lost / changed claims
   - rewrite sentence  ⇐ original paragraph: added claims
   The German multilingual model was tried first and called "die Hälfte" vs
   "50 Prozent" a contradiction; the English one gets it right.
3. Grammar: LanguageTool, new errors only.

Each paragraph gets a verdict and, if it fails, plain feedback a rewriter
can act on.

    .venv/bin/python -m vocab98.review original.txt rewrite.txt [--feedback out.txt] [--json out.json]
"""

from __future__ import annotations

import argparse
import json
import pathlib
import re

NLI_MODEL = "MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli"
# Thresholds: calibrated against hand labels of the 29-paragraph Haiku rewrite
# of Deutsche Bahn (spec §18). A claim is flagged as lost/added when its
# entailment is below LOST_MAX, as changed when contradiction ≥ CHANGED_MIN.
LOST_MAX = 0.05
CHANGED_MIN = 0.90

# Roles are facts too: an entailment model reads "Vorstand" → "Chef" as
# compatible, so roles are mapped to a canonical one and must carry over.
# Order matters (longest first).
ROLES = [
    ("vorstandsvorsitzend", "board chair"), ("aufsichtsratsvorsitzend", "supervisory chair"),
    ("stellvertret", "deputy"), ("vize", "deputy"),
    ("bevollmächtigt", "representative"), ("staatssekretär", "state secretary"),
    ("aufsichtsrat", "supervisory board"), ("aufsicht", "supervisory board"),
    ("betriebsrat", "works council"), ("vorstand", "board member"),
    ("vorsitzend", "chair"), ("präsident", "chair"), ("leiter", "chair"), ("chef", "chair"),
    ("geschäftsführ", "managing director"), ("direktor", "director"),
]
NUM = re.compile(r"\d+(?:[.,]\d+)*")
QUOTE = re.compile(r"„([^“”\"]+)[“”\"]|»([^«]+)«|\"([^\"]+)\"")


class NLI:
    def __init__(self, model: str = NLI_MODEL):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.torch = torch
        self.device = "mps" if torch.backends.mps.is_available() else "cpu"
        self.tok = AutoTokenizer.from_pretrained(model)
        self.model = AutoModelForSequenceClassification.from_pretrained(model).to(self.device).eval()
        self.labels = {i: l.lower()[:6] for i, l in self.model.config.id2label.items()}

    def __call__(self, premise: str, hypothesis: str) -> dict[str, float]:
        enc = self.tok(premise, hypothesis, return_tensors="pt", truncation=True, max_length=512).to(self.device)
        with self.torch.no_grad():
            p = self.torch.softmax(self.model(**enc).logits[0], -1).tolist()
        return {self.labels[i]: x for i, x in enumerate(p)}


# -- 1. fact inventory ---------------------------------------------------------

def _stem(w: str) -> str:
    w = w.lower()
    for e in ("ern", "en", "er", "es", "em", "e", "s", "n"):
        if w.endswith(e) and len(w) - len(e) >= 3:
            return w[: -len(e)]
    return w


def _present(name: str, text: str) -> bool:
    """Every word of the name appears in the text, inflection and hyphens
    aside (Deutsche Bahn AG ~ Deutschen Bahn AG, Infrastruktursparten ~
    Infrastruktur-Sparten)."""
    words = {_stem(w) for w in re.findall(r"\w+", text)}
    words |= {_stem(w) for w in re.findall(r"\w+", text.replace("-", "").replace("‐", ""))}
    return all(_stem(w) in words for w in re.findall(r"\w+", name.replace("-", "")))


# Phrase forms of the compound roles: "Vorsitzender des Vorstands" is a
# board chair just like "Vorstandsvorsitzender".
ROLE_PHRASES = [
    (r"vorsitzende\w*\s+des\s+vorstand\w*", "vorstandsvorsitzender"),
    (r"vorsitzende\w*\s+des\s+aufsichtsrat\w*", "aufsichtsratsvorsitzender"),
    (r"mitglied\w*\s+des\s+vorstand\w*", "vorstand"),
]


def roles(text: str) -> list[str]:
    """Canonical roles mentioned, in order (a word gives its longest match)."""
    out = []
    text = text.lower()
    for pattern, word in ROLE_PHRASES:
        text = re.sub(pattern, word, text)
    for w in re.findall(r"\w+", text):
        for stem, role in ROLES:
            if stem in w:
                out.append(role)
                break
    return out


def facts(nlp, text: str) -> dict[str, set[str]]:
    doc = nlp(text)
    names = {e.text for e in doc.ents if e.label_ in ("PER", "ORG", "LOC")}
    people = {e.text for e in doc.ents if e.label_ == "PER"}
    numbers = set(NUM.findall(text))
    units = set()
    for t in doc:
        if NUM.fullmatch(t.text) and t.i + 1 < len(doc):
            nxt = doc[t.i + 1]
            if nxt.is_alpha and (nxt.pos_ == "NOUN" or nxt.text in ("Millionen", "Milliarden", "Prozent")):
                units.add(f"{t.text} {nxt.text}")
    quoted = {next(g for g in m.groups() if g) for m in QUOTE.finditer(text)}
    return {"names": names, "people": people, "numbers": numbers, "units": units, "quoted": quoted}


def fact_issues(nlp, original: str, rewrite: str) -> tuple[list[str], set[str]]:
    """Issues, plus numbers that are new in the rewrite (judged by the claim
    check: "die Hälfte" → "50 Prozent" is fine if the sentence is entailed)."""
    a, b = facts(nlp, original), facts(nlp, rewrite)
    issues = []
    for kind in ("numbers", "quoted"):
        for x in sorted(a[kind] - b[kind]):
            issues.append(f"missing {kind[:-1]}: {x}")
    for x in sorted(a["names"]):
        if not _present(x, rewrite):
            issues.append(f"missing name: {x}")
    for x in sorted(b["people"]):
        if not _present(x, original):
            issues.append(f"new person: {x}")
    for u in sorted(a["units"]):
        num, unit = u.split(" ", 1)
        if num in b["numbers"] and not re.search(re.escape(num) + r"\s+(?:\w+\s+){0,2}" + re.escape(unit), rewrite):
            issues.append(f"unit changed: '{u}' (the number is there, the unit isn't next to it)")
    ra, rb = roles(original), roles(rewrite)
    for role in sorted(set(ra) - set(rb)):
        issues.append(f"role lost: '{role}' (e.g. a {role} became a more general word)")
    issues += number_context_issues(original, rewrite)
    issues += mood_issues(nlp, original, rewrite)
    return issues, b["numbers"] - a["numbers"]


# How exact a number is, and what it's measured against, is part of the
# fact (§29): "bis ca. 2030" → "bis 2030" claims precision the source
# doesn't; "Steigerung um 15 GW" (by) is not "auf 15 GW" (to).
HEDGES = {
    "approx": {"ca.", "ca", "circa", "zirka", "rund", "etwa", "ungefähr", "gut", "annähernd"},
    "more": {"über", "mehr als", "mindestens", "ab", "knapp über"},
    "less": {"unter", "weniger als", "knapp", "fast", "beinahe", "bis zu", "höchstens", "nahezu"},
}
_NUM = re.compile(r"\d+(?:[.,]\d+)*")


def _number_context(text: str) -> dict[str, tuple[str | None, str | None]]:
    """number → (hedge class, quantity preposition) from the 3 words before it."""
    out = {}
    for m in _NUM.finditer(text):
        before = " ".join(re.findall(r"[\wäöüß.]+", text[max(0, m.start() - 40):m.start()].lower())[-3:])
        hedge = next((cls for cls, words in HEDGES.items()
                      if any(re.search(r"(?:^|\s)" + re.escape(w) + r"$", before) or
                             re.search(r"(?:^|\s)" + re.escape(w) + r"\s", before + " ") for w in words)), None)
        prep = next((w for w in reversed(before.split()) if w in ("um", "auf", "von", "bis")), None)
        out.setdefault(m.group(0), (hedge, prep))
    return out


def number_context_issues(original: str, rewrite: str) -> list[str]:
    a, b = _number_context(original), _number_context(rewrite)
    issues = []
    for num, (hedge, prep) in a.items():
        if num not in b:
            continue   # a missing number is reported by fact_issues
        hedge_b, prep_b = b[num]
        if hedge != hedge_b:
            issues.append(f"number hedge changed: {num} ({hedge or 'exact'} → {hedge_b or 'exact'})")
        if prep and prep_b and prep != prep_b and "um" in (prep, prep_b):
            issues.append(f"'{prep} {num}' became '{prep_b} {num}' (by vs to)")
    return issues


def mood_issues(nlp, original: str, rewrite: str) -> list[str]:
    """A statement turned hypothetical or back: subjunctive finite verbs
    (Konjunktiv) appear or vanish. 'Waren … worden' → 'Wären … worden'."""
    def subjunctive(text):
        return any("Sub" in t.morph.get("Mood") for t in nlp(text) if "Fin" in t.morph.get("VerbForm"))
    a, b = subjunctive(original), subjunctive(rewrite)
    return [f"mood changed: {'subjunctive' if a else 'indicative'} → {'subjunctive' if b else 'indicative'}"] \
        if a != b else []


# -- 2. claims -------------------------------------------------------------------

def sentences(nlp, text: str) -> list[tuple[str, bool]]:
    """(sentence, is a clause). Verbless fragments ("Name (Rolle)", list
    headers) are left to the fact and role checks: machine translation
    garbles them ("Chef des Gesamtbetriebsrats" → "CEO")."""
    out = []
    for s in nlp(text).sents:
        if any(c.isalpha() for c in s.text) and len([t for t in s if t.is_alpha]) >= 3:
            out.append((s.text.strip(), any(t.pos_ in ("VERB", "AUX") for t in s)))
    return out


def claim_scores(nlp, mt, nli: NLI, original: str, rewrite: str) -> list[dict]:
    """NLI both ways for every clause: kept (original ⇐ rewrite) and
    supported (rewrite ⇐ original)."""
    o_s = [s for s, clause in sentences(nlp, original) if clause]
    r_s = [s for s, clause in sentences(nlp, rewrite) if clause]
    en = mt.translate([original, rewrite] + o_s + r_s)
    o_en, r_en = en[0], en[1]
    o_sen, r_sen = en[2:2 + len(o_s)], en[2 + len(o_s):]
    out = []
    for de, s in zip(o_s, o_sen):
        p = nli(r_en, s)
        out.append({"side": "original", "de": de, "en": s, "entail": round(p["entail"], 3),
                    "contra": round(p["contra"], 3)})
    for de, s in zip(r_s, r_sen):
        p = nli(o_en, s)
        out.append({"side": "rewrite", "de": de, "en": s, "entail": round(p["entail"], 3),
                    "contra": round(p["contra"], 3)})
    return out


def claim_issues(scores: list[dict], new_numbers: set[str], lost_max: float = LOST_MAX,
                 changed_min: float = CHANGED_MIN) -> list[str]:
    issues = []
    for c in scores:
        orig = c["side"] == "original"
        if c["contra"] >= changed_min:
            what = "changed" if orig else "contradicts the original"
        elif c["entail"] < lost_max:
            what = "lost" if orig else "adds something not in the original"
        else:
            continue
        issues.append(f"{what}: „{c['de']}“ (EN: {c['en']})")
    for c in scores:   # a new number is fine only inside a supported sentence
        if c["side"] == "rewrite" and c["entail"] < 0.5:
            for n in new_numbers:
                if n in c["de"]:
                    issues.append(f"new number not in the original: {n} in „{c['de']}“")
    return issues


# -- run ---------------------------------------------------------------------------

def review(original_paras: list[str], rewrite_paras: list[str], res=None, checker=None, nli=None) -> list[dict]:
    from vocab98 import checks, resources
    res = res or resources.load()
    checker = checker or checks.Checker()
    nli = nli or NLI()
    out = []
    for i, (a, b) in enumerate(zip(original_paras, rewrite_paras), 1):
        if a.strip() == b.strip():
            out.append({"para": i, "ok": True, "facts": [], "claims": [], "grammar": []})
            continue
        f, new_numbers = fact_issues(res.nlp, a, b)
        scores = claim_scores(res.nlp, checker.mt, nli, a, b)
        c = claim_issues(scores, new_numbers)
        from vocab98.agreement import new_agreement_errors
        g = (checks.new_grammar_errors(a, b, strict=True) + checks.german_sanity(res, a, b)
             + new_agreement_errors(res.nlp, a, b))
        out.append({"para": i, "ok": not (f or c or g), "facts": f, "claims": c, "grammar": g,
                    "scores": scores, "new_numbers": sorted(new_numbers)})
    return out


def feedback(results: list[dict]) -> str:
    lines = []
    for r in results:
        if r["ok"]:
            continue
        lines.append(f"Paragraph {r['para']}:")
        lines += [f"  - {x}" for x in r["facts"] + r["claims"]]
        lines += [f"  - grammar: LanguageTool rule {x}" for x in r["grammar"]]
    return "\n".join(lines) or "All paragraphs pass."


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("original", type=pathlib.Path)
    ap.add_argument("rewrite", type=pathlib.Path)
    ap.add_argument("--feedback", type=pathlib.Path)
    ap.add_argument("--json", type=pathlib.Path)
    args = ap.parse_args()
    a = [ln for ln in args.original.read_text(encoding="utf-8").splitlines() if ln.strip()]
    b = [ln for ln in args.rewrite.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if len(a) != len(b):
        raise SystemExit(f"paragraph count differs: {len(a)} vs {len(b)}")
    results = review(a, b)
    ok = sum(r["ok"] for r in results)
    print(f"{ok}/{len(results)} paragraphs pass")
    print(feedback(results))
    if args.feedback:
        args.feedback.write_text(feedback(results) + "\n", encoding="utf-8")
    if args.json:
        args.json.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
