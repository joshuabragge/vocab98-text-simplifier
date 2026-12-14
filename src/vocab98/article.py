"""An article as paragraphs of sentences, scored with the pipeline's
counting rules. Used by the sentence-level rewriters (round trip, model
paths) to find hard sentences and to measure a candidate's gain."""

from __future__ import annotations

from vocab98 import pipeline


class Article:
    def __init__(self, res, reader, paragraphs: list[str]):
        self.res, self.reader, self.p = res, reader, pipeline.Params()
        self.sents = [[s.text.strip() for s in res.nlp(para).sents if s.text.strip()] for para in paragraphs]

    def paragraphs(self) -> list[str]:
        return [" ".join(s) for s in self.sents]

    def doc(self):
        return pipeline.Doc(self.res, pipeline.analyse(self.res, self.paragraphs(), self.p), self.reader, self.p)

    def _uncovered(self, d, keep: set[str]) -> list[str]:
        unc = pipeline.uncovered_counts(d)
        words = []
        for t in d.counted():
            if t.key in unc and t.key not in keep and t.text not in words:
                words.append(t.text)
        return words

    def _verdicts(self, context: str | None) -> dict | None:
        """In-context cognate decisions of the sentence being rewritten, so
        its paraphrases reuse them instead of being translated one by one."""
        if context is None or not self.p.cognate_context:
            return None
        return pipeline.cognate_verdicts(pipeline.analyse(self.res, [context], self.p))

    def uncovered_words(self, text: str, keep: set[str], context: str | None = None) -> list[str]:
        """Uncovered words of one text, minus the protected `keep` words.
        `context`: the sentence `text` paraphrases (reuse its cognate decisions)."""
        return self.uncovered_words_many([text], keep, context)[0]

    def uncovered_words_many(self, texts: list[str], keep: set[str],
                             context: str | None = None) -> list[list[str]]:
        """uncovered_words for many texts: parsed in one spaCy batch, with
        the cognate checks they still need translated in one batch."""
        verdicts = self._verdicts(context)
        docs = list(self.res.nlp.pipe(texts, batch_size=64))
        pending: list = []
        toks = [pipeline.analyse(self.res, [t], self.p, docs=[doc], cognate_verdicts=verdicts,
                                 cognate_pending=pending) for t, doc in zip(texts, docs)]
        pipeline.resolve_cognates(pending)
        return [self._uncovered(pipeline.Doc(self.res, tk, self.reader, self.p), keep) for tk in toks]
