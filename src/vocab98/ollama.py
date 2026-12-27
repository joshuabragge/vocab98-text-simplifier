"""Open local models through Ollama, with the same interface as the Apple
bridge (apple_sentence.AppleFM), so the rewriters can swap models (§24).

    OllamaLLM("qwen3:8b").request(instructions=..., prompt=..., mode="rewrite", samples=4, temperature=0.8)

Modes mirror applefm: "text", "rewrite" (sentence + replacement list),
"alternatives" (up to three words), "bool". Structured modes use Ollama's
JSON-schema output. samples == 1 → temperature 0; samples > 1 → seeds 1…N.
Thinking models (Qwen3) run with thinking off: it's slower and these tasks
don't need it.
"""

from __future__ import annotations

import json
import time

import requests

URL = "http://localhost:11434/api/chat"
SCHEMAS = {
    # replacements before sentence: plan, then write (§27 item 2)
    "rewrite": {"type": "object", "properties": {
        "replacements": {"type": "array", "items": {"type": "object", "properties": {
            "original": {"type": "string"}, "simple": {"type": "string"}}, "required": ["original", "simple"]}},
        "sentence": {"type": "string"}},
        "required": ["replacements", "sentence"]},
    "alternatives": {"type": "object", "properties": {
        "words": {"type": "array", "items": {"type": "string"}, "maxItems": 3}}, "required": ["words"]},
    "bool": {"type": "object", "properties": {"answer": {"type": "boolean"}}, "required": ["answer"]},
}


# Sampling each model card recommends (§27 item 4). Qwen3, non-thinking
# mode: temperature 0.7, top-p 0.8, top-k 20, min-p 0, and no greedy
# decoding; a single answer uses the same settings with a fixed seed, so it
# stays reproducible. Models not listed: greedy for one answer, temperature
# 0.8 for several.
SAMPLING = {
    "qwen3": {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "min_p": 0.0},
    "llama3.1": {"temperature": 0.6, "top_p": 0.9},
}


class OllamaLLM:
    def __init__(self, model: str):
        self.model = model
        self.calls = self.answers = self.errors = 0
        self.seconds = 0.0
        self.tokens_out = 0

    def _one(self, instructions: str, prompt: str, mode: str, temperature: float, seed: int,
             choices: list[str] | None = None) -> str:
        options = {"temperature": temperature, "seed": seed, "num_predict": 512}
        preset = next((v for k, v in SAMPLING.items() if self.model.startswith(k)), None)
        if preset and mode != "choice":   # choosing among options stays greedy, as measured (#6)
            options.update(preset)
        body = {"model": self.model, "stream": False, "think": False,
                "messages": [{"role": "system", "content": instructions}, {"role": "user", "content": prompt}],
                "options": options}
        if mode == "choice":
            body["format"] = {"type": "object", "properties": {"choice": {"type": "string", "enum": choices or []}},
                              "required": ["choice"]}
        elif mode in SCHEMAS:
            body["format"] = SCHEMAS[mode]
        r = requests.post(URL, json=body, timeout=600)
        r.raise_for_status()
        data = r.json()
        self.tokens_out += data.get("eval_count", 0)
        return data["message"]["content"]

    def request(self, instructions: str, prompt: str, mode: str = "text", samples: int = 1,
                temperature: float | None = None, choices: list[str] | None = None) -> dict:
        t = time.time()
        self.calls += 1
        out = []
        try:
            for i in range(max(1, samples)):
                temp = 0.0 if samples <= 1 else (temperature or 0.8)
                raw = self._one(instructions, prompt, mode, temp, i + 1, choices)
                out.append(json.loads(raw) if mode in SCHEMAS or mode == "choice" else raw)
        except Exception as e:  # network, JSON
            self.errors += 1
            self.seconds += time.time() - t
            return {"error": str(e)}
        self.seconds += time.time() - t
        if mode == "rewrite":
            return {"rewrites": out}
        if mode == "alternatives":
            return {"alternatives": [o.get("words", []) for o in out]}
        if mode == "bool":
            return {"answers": [bool(o.get("answer")) for o in out]}
        if mode == "choice":
            return {"choices": [o.get("choice") for o in out]}
        return {"texts": out}

    def rewrites(self, instructions: str, prompt: str, samples: int) -> list[dict]:
        out = []
        rounds = [(1, None)] if samples == 0 else [(1, None), (samples, 0.8)]
        for n, temp in rounds:
            r = self.request(instructions=instructions, prompt=prompt, mode="rewrite", samples=n, temperature=temp)
            out += r.get("rewrites", [])
        self.answers += len(out)
        return out

    def ask(self, instructions: str, prompt: str) -> str | None:
        r = self.request(instructions=instructions, prompt=prompt, mode="text")
        return (r.get("texts") or [None])[0]


def make(spec: str):
    """'apple' or 'ollama:<model>' → a client with the applefm interface."""
    if spec == "apple":
        from vocab98.apple import AppleFM
        return AppleFM()
    if spec.startswith("ollama:"):
        return OllamaLLM(spec.split(":", 1)[1])
    raise ValueError(spec)
