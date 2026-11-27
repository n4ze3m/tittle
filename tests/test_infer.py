import unittest

import numpy as np

from tittle.infer import Punctuator, cut, plain

PIECES = ["▁", "▁the", "▁cat", "s", "a", "t"]


def fake(labels):
    """A model that gives every piece the labels of its place in the list."""

    def run(ids):
        out = [np.zeros((len(ids), 4)), np.zeros((len(ids), 4)), np.zeros((len(ids), 3))]
        for i in range(len(ids)):
            for k in range(3):
                out[k][i, labels[i % len(labels)][k]] = 1
        return out

    return run


class Infer(unittest.TestCase):
    def test_plain(self):
        self.assertEqual(plain("Okay, so I'm here. It's 2026!"), ["okay", "so", "i'm", "here", "it's", "twenty", "twenty", "six"])
        self.assertEqual(plain("R&D cost 12,500"), ["r", "and", "d", "cost", "twelve", "thousand", "five", "hundred"])
        self.assertEqual(plain("  "), [])

    def test_cut(self):
        vocab = {p: i + 1 for i, p in enumerate(PIECES)}
        self.assertEqual(cut("cats", vocab, 4), [3, 4])
        self.assertEqual(cut("the", vocab, 4), [2])
        self.assertEqual(cut("x", vocab, 4), [1])

    def test_join(self):
        p = Punctuator(None, PIECES, {"iphone": "iPhone"})
        words = "it cost twenty twenty six dollars for an iphone".split()
        labels = [(0, 0, 0), (0, 0, 0), (0, 0, 1), (0, 0, 2), (1, 0, 2), (0, 0, 0), (0, 0, 0), (0, 0, 0), (2, 3, 0)]
        self.assertEqual(" ".join(w for w in p.join(words, labels) if w), "It cost 2026, dollars for an iPhone.")
        p.digits = False
        self.assertEqual(" ".join(w for w in p.join(words, labels) if w), "It cost twenty twenty six, dollars for an iPhone.")

    def test_join_shortens_a_run_that_is_no_number(self):
        p = Punctuator(None, PIECES)
        words = "ten dollars each".split()
        labels = [(0, 0, 1), (0, 0, 2), (2, 0, 0)]
        self.assertEqual(p.join(words, labels), ["10", "dollars", "each."])

    def test_join_repairs_a_number_marked_in_part(self):
        p = Punctuator(None, PIECES)
        words = "there were one hundred and fifty people".split()
        labels = [(0, 0, 0)] * 5 + [(1, 0, 1), (2, 0, 0)]
        self.assertEqual(p.join(words, labels), ["There", "were", "150,", "", "", "", "people."])
        words = "three hundred and sixty five days and one twenty dollar bill".split()
        labels = [(0, 0, 1), (0, 0, 2)] + [(0, 0, 0)] * 6 + [(0, 0, 1), (0, 0, 0), (2, 0, 0)]
        self.assertEqual(" ".join(w for w in p.join(words, labels) if w), "365 days and one 20 dollar bill.")
        words = "between three hundred and five hundred".split()
        labels = [(0, 0, 0), (0, 0, 1), (0, 0, 2), (0, 0, 0), (0, 0, 1), (2, 0, 2)]
        self.assertEqual(" ".join(w for w in p.join(words, labels) if w), "Between 300 and 500.")

    def test_text_closes_the_sentence(self):
        p = Punctuator(fake([(0, 0, 0)]), PIECES)
        self.assertEqual(p.text("the cat sat"), "The cat sat.")
        self.assertEqual(p.text("the cat sat", complete=False), "the cat sat")
        self.assertEqual(p.text(""), "")

    def test_long_text_is_read_in_windows(self):
        p = Punctuator(fake([(0, 0, 0)]), PIECES)
        words = ["the"] * 500
        self.assertEqual(len(p.labels(words)), 500)


if __name__ == "__main__":
    unittest.main()
