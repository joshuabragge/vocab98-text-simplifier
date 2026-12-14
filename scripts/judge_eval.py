"""Can Apple's on-device model judge a single word swap? (spec §20, step B)

Uses the 49 swaps hand-labelled this session (calibrate_ngram.GOOD / BAD),
with the sentences logged in past runs, and asks the model a yes/no
question through applefm's "bool" mode: greedy, and a majority vote of 5
samples. Reports accuracy, how many bad swaps it catches, how many good
ones it wrongly rejects.

    .venv/bin/python scripts/judge_eval.py
"""

from __future__ import annotations

import collections
import glob
import json

from calibrate_ngram import BAD, GOOD

from vocab98.apple import AppleFM

PROMPTS = {
    "de": ("Du prüfst Wortersetzungen in deutschen Sätzen für Sprachlernende. Antworte true, wenn der "
           "neue Satz in diesem Zusammenhang genau dasselbe bedeutet wie der alte. Antworte false, wenn "
           "sich die Bedeutung ändert, auch nur leicht, oder wenn das neue Wort hier nicht passt.",
           "Alter Satz: {before}\nNeuer Satz: {after}\nErsetzt: „{orig}“ durch „{new}“\n"
           "Bedeutet der neue Satz genau dasselbe?"),
    "en": ("You check single-word substitutions in German sentences. Answer true only if the new "
           "sentence means exactly the same as the old one in this context. Answer false if the meaning "
           "changes even slightly, or if the new word does not fit here.",
           "Old sentence: {before}\nNew sentence: {after}\nReplaced: \"{orig}\" with \"{new}\"\n"
           "Does the new sentence mean exactly the same?"),
}


def main() -> None:
    found = {}
    for f in sorted(glob.glob("data/runs/*/attempts-*.jsonl")):
        for line in open(f, encoding="utf-8"):
            a = json.loads(line)
            pair = (a["key"], a["new"])
            if a["kind"] in ("synonym", "frequency", "learning") and pair not in found:
                found[pair] = (a["before"], a["after"])
    cases = [(p, True) for p in GOOD if p in found] + [(p, False) for p in BAD if p in found]
    fm = AppleFM()
    for lang, (instr, tmpl) in PROMPTS.items():
        for mode, samples in (("greedy", 1), ("vote of 5", 5)):
            tally = collections.Counter()
            wrong = []
            for (orig, new), good in cases:
                before, after = found[(orig, new)]
                req = {"instructions": instr, "prompt": tmpl.format(before=before, after=after, orig=orig, new=new),
                       "mode": "bool", "samples": samples}
                if samples > 1:
                    req["temperature"] = 0.8
                ans = fm.request(**req).get("answers")
                if not ans:
                    tally["error"] += 1
                    continue
                says_good = sum(ans) > len(ans) / 2
                tally[("good" if good else "bad", "accept" if says_good else "reject")] += 1
                if says_good != good:
                    wrong.append(f"{orig}→{new}")
            ok = tally[("good", "accept")] + tally[("bad", "reject")]
            n = sum(v for k, v in tally.items() if k != "error")
            n_bad = sum(1 for _, g in cases if not g)
            n_good = len(cases) - n_bad
            print(f"{lang} {mode:9}: accuracy {ok}/{n}  bad caught {tally[('bad', 'reject')]}/{n_bad}  "
                  f"good wrongly rejected {tally[('good', 'reject')]}/{n_good}  errors {tally['error']}")
            print(f"    wrong: {', '.join(wrong)}")
    print(f"model calls {fm.calls}, {fm.seconds:.0f}s")


if __name__ == "__main__":
    main()
