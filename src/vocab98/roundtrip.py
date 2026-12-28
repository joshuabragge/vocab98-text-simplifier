"""Round-trip paraphrasing: German → English n-best → German n-best with
Helsinki-NLP opus-mt (§22). Translation models tend to return the most
common phrasing, which is what a simplifier wants.

- CT2Pivot (default): the models converted to CTranslate2, all hard
  sentences of a round in one batch. Float32 (data/ct2-fp32, 284 MB per
  model) gives the same output as PyTorch, about twice as fast. Int8
  (data/ct2, 73 MB) is smaller, but its output depends on which sentences
  share a batch, and more wrong paraphrases got through (§23).
- Pivot: the original PyTorch models, one sentence at a time
  (local_pipeline.py --generator hf).
- OllamaPivot: the same round trip through a translation model served by
  Ollama (an instruction model, not a dedicated MT model).

Conversion (scripts/setup_data.sh does it; add --quantization int8 for data/ct2):

    .venv/bin/ct2-transformers-converter --model Helsinki-NLP/opus-mt-de-en \\
        --output_dir data/ct2/opus-mt-de-en --quantization int8
    (same for opus-mt-en-de)
"""

from __future__ import annotations

import os
import pathlib

from vocab98 import paths


class CT2Pivot:
    def __init__(self, root: pathlib.Path = paths.DATA / "ct2-fp32", compute_type: str = "float32"):
        """`root` holds the converted models: data/ct2-fp32 (float32, the
        default) or data/ct2 (int8: output depends on batch composition, §23)."""
        import ctranslate2
        from transformers import MarianTokenizer

        threads = os.cpu_count() or 4
        self.tok_de = MarianTokenizer.from_pretrained("Helsinki-NLP/opus-mt-de-en")
        self.tok_en = MarianTokenizer.from_pretrained("Helsinki-NLP/opus-mt-en-de")
        self.de_en = ctranslate2.Translator(str(root / "opus-mt-de-en"), device="cpu", compute_type=compute_type,
                                            intra_threads=threads)
        self.en_de = ctranslate2.Translator(str(root / "opus-mt-en-de"), device="cpu", compute_type=compute_type,
                                            intra_threads=threads)

    def _run(self, translator, tok, texts: list[str], n: int) -> list[list[str]]:
        if not texts:
            return []
        src = [tok.convert_ids_to_tokens(tok.encode(t)) for t in texts]
        res = translator.translate_batch(src, beam_size=max(4, n), num_hypotheses=n, max_batch_size=32)
        return [[tok.decode(tok.convert_tokens_to_ids(h), skip_special_tokens=True) for h in r.hypotheses]
                for r in res]

    def translate(self, texts: list[str]) -> list[str]:
        """German → English, 1-best (a fast drop-in for checks.Translator)."""
        return [h[0] for h in self._run(self.de_en, self.tok_de, texts, 1)]

    def paraphrase_batch(self, sentences: list[str], n_en: int = 3, n_de: int = 4) -> list[list[str]]:
        ens = self._run(self.de_en, self.tok_de, sentences, n_en)
        flat = [e for es in ens for e in es]
        des = self._run(self.en_de, self.tok_en, flat, n_de)
        out, k = [], 0
        for s, es in zip(sentences, ens):
            cands = [d for group in des[k:k + len(es)] for d in group]
            k += len(es)
            out.append([c for c in dict.fromkeys(cands) if c != s])
        return out


class OllamaPivot:
    """The round trip through a translation model served by Ollama."""

    def __init__(self, model: str):
        self.model = model
        self.calls = 0

    def _translate(self, text: str, src: str, src_code: str, tgt: str, tgt_code: str,
                   temperature: float, seed: int) -> str:
        import requests

        if "translategemma" in self.model:
            prompt = (
                f"You are a professional {src} ({src_code}) to {tgt} ({tgt_code}) translator. "
                f"Your goal is to accurately convey the meaning and nuances of the original {src} text while "
                f"adhering to {tgt} grammar, vocabulary, and cultural sensitivities.\n"
                f"Produce only the {tgt} translation, without any additional explanations or commentary. "
                f"Please translate the following {src} text into {tgt}:\n\n\n{text}")
        else:
            prompt = f"Translate the following {src} text into {tgt}. Output only the translation.\n\n{text}"

        res = requests.post(
            "http://localhost:11434/api/chat",
            json={
                "model": self.model,
                "stream": False,
                "think": False,
                "messages": [{"role": "user", "content": prompt}],
                "options": {"temperature": temperature, "seed": seed, "num_predict": 512},
            },
            timeout=600,
        )
        res.raise_for_status()
        self.calls += 1
        return " ".join(res.json()["message"]["content"].split())

    def _nbest(self, text: str, direction: str, n: int) -> list[str]:
        src, tgt = ("German", "English") if direction == "de-en" else ("English", "German")
        src_code, tgt_code = ("de", "en") if direction == "de-en" else ("en", "de")
        out = [self._translate(text, src, src_code, tgt, tgt_code, 0.0, 1)]
        for seed in range(2, n + 1):
            out.append(self._translate(text, src, src_code, tgt, tgt_code, 0.8, seed))
        seen, results = set(), []
        for t in out:
            if t and t not in seen:
                seen.add(t)
                results.append(t)
        return results

    def paraphrase_batch(self, sentences: list[str], n_en: int = 3, n_de: int = 4) -> list[list[str]]:
        out = []
        for s in sentences:
            cands = []
            for en in self._nbest(s, "de-en", n_en):
                cands.extend(self._nbest(en, "en-de", n_de))
            out.append([c for c in dict.fromkeys(cands) if c != s])
        return out

    def close(self):
        import requests

        requests.post("http://localhost:11434/api/generate", json={"model": self.model, "keep_alive": 0}, timeout=60)


class Pivot:
    def __init__(self):
        import torch
        from transformers import MarianMTModel, MarianTokenizer

        self.torch = torch
        self.dev = "mps" if torch.backends.mps.is_available() else "cpu"
        self.de_en = (MarianTokenizer.from_pretrained("Helsinki-NLP/opus-mt-de-en"),
                      MarianMTModel.from_pretrained("Helsinki-NLP/opus-mt-de-en").to(self.dev).eval())
        self.en_de = (MarianTokenizer.from_pretrained("Helsinki-NLP/opus-mt-en-de"),
                      MarianMTModel.from_pretrained("Helsinki-NLP/opus-mt-en-de").to(self.dev).eval())

    def nbest(self, pair, text: str, n: int) -> list[str]:
        tok, model = pair
        enc = tok([text], return_tensors="pt", truncation=True).to(self.dev)
        with self.torch.no_grad():
            out = model.generate(**enc, num_beams=max(n, 4), num_return_sequences=n, max_new_tokens=256)
        return list(dict.fromkeys(tok.decode(o, skip_special_tokens=True) for o in out))

    def paraphrases(self, de: str, n_en: int = 3, n_de: int = 4) -> list[str]:
        out = []
        for en in self.nbest(self.de_en, de, n_en):
            out += self.nbest(self.en_de, en, n_de)
        return list(dict.fromkeys(out))
