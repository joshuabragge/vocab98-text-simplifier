"""Deterministic German agreement checks on spaCy's parse (spec §21).

LanguageTool misses some agreement errors in long sentences ("Die
Passagiere half … zu", "gab es der Bahnbeirat"). Two checks on spaCy's
morphology (de_core_news_lg, TIGER dependencies):

- subject–verb: a finite verb and its subject (dep "sb") must agree in
  number, and for pronoun subjects in person. A coordinated subject
  ("A und B") counts as plural.
- noun phrase: articles, pronouns and adjectives attached to a noun (dep
  "nk") must agree with it in case, number and gender where both are
  marked (gender only in the singular: plural articles don't mark it);
- an adjective in front of its noun takes an ending ("dem tschechisch
  ČD-Netz" is wrong), except invariable ones (lila, rosa, Schweizer …).

Not covered: case required by a verb ("es gab der Bahnbeirat").

Only errors that are new compared with the original count, so a parser
mistake that's in both versions cancels out.
"""

from __future__ import annotations

import collections


def _f(tok, key: str) -> str | None:
    v = tok.morph.get(key)
    return v[0] if v else None


INVARIABLE = {"lila", "rosa", "orange", "beige", "extra", "super", "prima", "klasse", "online", "live"}


def agreement_errors(doc) -> list[str]:
    errs = []
    for t in doc:
        if t.pos_ in ("VERB", "AUX") and _f(t, "VerbForm") == "Fin":
            for s in t.children:
                if s.dep_ != "sb":
                    continue
                coordinated = any(c.dep_ == "cd" for c in s.children)
                s_num = "Plur" if coordinated else _f(s, "Number")
                v_num = _f(t, "Number")
                if s_num and v_num and s_num != v_num:
                    errs.append(f"subject–verb number: {s.text} … {t.text}")
                if s.pos_ == "PRON" and not coordinated:
                    s_per, v_per = _f(s, "Person"), _f(t, "Person")
                    if s_per and v_per and s_per != v_per:
                        errs.append(f"subject–verb person: {s.text} … {t.text}")
        if t.pos_ == "NOUN":
            for m in t.children:
                if m.dep_ != "nk" or m.pos_ not in ("DET", "ADJ", "PRON") or m.i > t.i:
                    continue
                plural = "Plur" in (_f(m, "Number"), _f(t, "Number"))
                for key in ("Case", "Number") if plural else ("Case", "Number", "Gender"):
                    a, b = _f(m, key), _f(t, key)
                    if a and b and a != b:
                        errs.append(f"noun phrase {key.lower()}: {m.text} {t.text}")
                        break
                if (m.pos_ == "ADJ" and m.text.lower() == m.lemma_.lower() and m.text.lower() not in INVARIABLE
                        and not (m.text[:1].isupper() and m.text.endswith("er")) and m.i + 1 <= t.i):
                    errs.append(f"noun phrase ending: {m.text} {t.text} (adjective before a noun needs an ending)")
    return errs


def new_agreement_errors(nlp, before: str, after: str) -> list[str]:
    old = collections.Counter(e.split(":")[0] for e in agreement_errors(nlp(before)))
    out = []
    for e in agreement_errors(nlp(after)):
        kind = e.split(":")[0]
        if old[kind] > 0:
            old[kind] -= 1
        else:
            out.append(e)
    return out
