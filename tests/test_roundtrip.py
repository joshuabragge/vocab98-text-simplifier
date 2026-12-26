"""Tests for vocab98.roundtrip.ban_sequences using a tiny fake tokenizer."""

import unittest

from vocab98.roundtrip import ban_sequences


class FakeTokenizer:
    """Stands in for a HF tokenizer: ids are character code points."""

    def __call__(self, text_target, add_special_tokens=False):
        return {"input_ids": [ord(c) for c in text_target]}

    def convert_ids_to_tokens(self, ids):
        return [chr(i) for i in ids]


class BanSequencesTest(unittest.TestCase):
    def setUp(self):
        self.tok = FakeTokenizer()

    def test_lowercase_word_gives_both_cases(self):
        result = ban_sequences(self.tok, ["haus"])
        self.assertEqual(len(result), 2)
        self.assertIn(list("haus"), result)
        self.assertIn(list("Haus"), result)

    def test_capitalized_word_gives_one_sequence(self):
        result = ban_sequences(self.tok, ["Haus"])
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0], list("Haus"))

    def test_empty_word_list(self):
        self.assertEqual(ban_sequences(self.tok, []), [])


if __name__ == "__main__":
    unittest.main()
