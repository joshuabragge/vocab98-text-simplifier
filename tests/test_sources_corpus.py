import collections
import unittest

import numpy as np

from vocab98.ngram import BITS, NgramModel
from vocab98.sources import corpus

SENTENCES = ["die alte stadt ist schön", "die alte burg ist schön", "die alte stadt ist groß",
             "die alte burg ist groß", "er kauft ein brot", "er kauft ein auto"]


def model() -> NgramModel:
    vocab = {"<s>": 0, "</s>": 1}
    grams = {n: collections.Counter() for n in (1, 2, 3)}
    for s in SENTENCES:
        ids = [0, 0] + [vocab.setdefault(w, len(vocab)) for w in s.split()] + [1]
        for n in (1, 2, 3):
            for i in range(2 - n + 1, len(ids) - n + 1):
                key = 0
                for x in ids[i:i + n]:
                    key = (key << BITS) | x
                grams[n][key] += 1
    tables = {n: (np.array(sorted(g), np.uint64), np.array([g[k] for k in sorted(g)], np.uint32))
              for n, g in grams.items()}
    return NgramModel(vocab, tables, sum(grams[1].values()))


class CorpusSourceTests(unittest.TestCase):
    def test_fill_finds_the_words_seen_in_the_slot(self):
        lm = model()
        got = corpus.fill(lm, ["die", "alte"], ["ist", "schön"])
        self.assertEqual({lm.vocab["stadt"], lm.vocab["burg"]}, set(got))

    def test_words_with_the_same_neighbours_are_close(self):
        lm = model()
        row_of, _, vec = corpus.vectors(lm, n_words=50, n_ctx=50, dims=4)
        sim = lambda a, b: float(vec[row_of[lm.vocab[a]]] @ vec[row_of[lm.vocab[b]]])
        self.assertGreater(sim("stadt", "burg"), sim("stadt", "brot"))

    def test_vectors_are_deterministic(self):
        a, b = (corpus.vectors(model(), 50, 50, 4)[2] for _ in range(2))
        np.testing.assert_array_equal(a, b)


if __name__ == "__main__":
    unittest.main()
