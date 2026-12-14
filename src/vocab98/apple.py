"""Clients for the Swift bridges to Apple's on-device frameworks (macOS 26).
Build the binaries first: swift/README.md.

- AppleFM: the on-device language model (FoundationModels).
- AppleTranslate: the Translation framework, used as a translator
  independent of the opus-mt models that generate round-trip paraphrases,
  so the meaning check doesn't share their blind spots (§23).
"""

from __future__ import annotations

import json
import pathlib
import subprocess
import time

from vocab98 import paths


class AppleFM:
    """One JSON request per line; see swift/applefm/main.swift for modes."""

    def __init__(self, binary: pathlib.Path = paths.APPLEFM):
        self.p = subprocess.Popen([str(binary)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        self.calls, self.answers, self.errors, self.seconds = 0, 0, 0, 0.0

    def request(self, **req) -> dict:
        t = time.time()
        self.p.stdin.write(json.dumps(req) + "\n")
        self.p.stdin.flush()
        out = json.loads(self.p.stdout.readline())
        self.calls += 1
        self.seconds += time.time() - t
        if "error" in out:
            self.errors += 1
        return out

    def rewrites(self, instructions: str, prompt: str, samples: int) -> list[dict]:
        """Greedy answer plus `samples` sampled ones, in rewrite mode."""
        out = []
        for n, temp in ((1, None), (samples, 0.8)):
            r = self.request(instructions=instructions, prompt=prompt, mode="rewrite", samples=n,
                             **({"temperature": temp} if temp else {}))
            out += r.get("rewrites", [])
        self.answers += len(out)
        return out

    def ask(self, instructions: str, prompt: str) -> str | None:
        """One greedy text answer, or None on error."""
        r = self.request(instructions=instructions, prompt=prompt, mode="text")
        return (r.get("texts") or [None])[0]


class AppleTranslate:
    def __init__(self, binary: pathlib.Path = paths.APPLETRANSLATE):
        self.p = subprocess.Popen([str(binary)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        self.cache: dict[str, str] = {}

    def translate(self, texts: list[str], src: str = "de", tgt: str = "en") -> list[str]:
        todo = [t for t in dict.fromkeys(texts) if (src, tgt, t) not in self.cache]
        if todo:
            self.p.stdin.write(json.dumps({"texts": todo, "from": src, "to": tgt}) + "\n")
            self.p.stdin.flush()
            out = json.loads(self.p.stdout.readline())
            for s, en in zip(todo, out.get("texts", todo)):
                self.cache[(src, tgt, s)] = en
        return [self.cache[(src, tgt, t)] for t in texts]
