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

Conversion (scripts/setup_data.sh does it; add --quantization int8 for data/ct2):

    .venv/bin/ct2-transformers-converter --model Helsinki-NLP/opus-mt-de-en \\
        --output_dir data/ct2/opus-mt-de-en --quantization int8
    (same for opus-mt-en-de)

`paraphrase_batch` accepts `banned`: per sentence, a list of German words that
must not appear in the candidates. Those words (and their capitalized forms)
are converted to token sequences and suppressed during the en→de step, so the
model avoids emitting them while it still paraphrases freely otherwise.
"""

from __future__ import annotations

import os
import pathlib

from vocab98 import paths


def ban_sequences(tok, words: list[str]) -> list[list[str]]:
    """Token sequences for `suppress_sequences`: each word plus its
    capitalized form, encoded without special tokens."""
    out = []
    for word in words:
        for variant in (word, word[:1].upper() + word[1:]):
            ids = tok(text_target=variant, add_special_tokens=False)["input_ids"]
            seq = tok.convert_ids_to_tokens(ids)
            if seq and seq not in out:
                out.append(seq)
    return out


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

    def _run(self, translator, tok, texts: list[str], n: int, suppress=None) -> list[list[str]]:
        if not texts:
            return []
        src = [tok.convert_ids_to_tokens(tok.encode(t)) for t in texts]
        res = translator.translate_batch(
            src, beam_size=max(4, n), num_hypotheses=n, max_batch_size=32, suppress_sequences=suppress)
        return [[tok.decode(tok.convert_tokens_to_ids(h), skip_special_tokens=True) for h in r.hypotheses]
                for r in res]

    def translate(self, texts: list[str]) -> list[str]:
        """German → English, 1-best (a fast drop-in for checks.Translator)."""
        return [h[0] for h in self._run(self.de_en, self.tok_de, texts, 1)]

    def paraphrase_batch(self, sentences: list[str], n_en: int = 3, n_de: int = 4,
                         banned: list[list[str]] | None = None) -> list[list[str]]:
        ens = self._run(self.de_en, self.tok_de, sentences, n_en)
        if banned is None:
            flat = [e for es in ens for e in es]
            des = self._run(self.en_de, self.tok_en, flat, n_de)
        out, k = [], 0
        for i, (s, es) in enumerate(zip(sentences, ens)):
            if banned is None:
                cands = [d for group in des[k:k + len(es)] for d in group]
                k += len(es)
            else:
                sup = ban_sequences(self.tok_en, banned[i]) or None
                des_i = self._run(self.en_de, self.tok_en, es, n_de, suppress=sup)
                cands = [d for group in des_i for d in group]
            out.append([c for c in dict.fromkeys(cands) if c != s])
        return out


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
