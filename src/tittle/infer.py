"""Puts commas, full stops, question marks, capitals and digits back into lower-case words.

    python -m tittle.infer --weights weights --text "okay so i was born in nineteen eighty four"

    from tittle.infer import Punctuator
    p = Punctuator.load("weights")
    p.text("okay so i was born in nineteen eighty four")   ->  "Okay, so I was born in 1984."
"""
import argparse
import json
import os
import re
import sys

import numpy as np

from tittle.numbers import integer_readings, spoken_to_digits, widen

MARKS = ["", ",", ".", "?"]
TOKEN = re.compile(r"\d[\d,]*\d|\d|[^\W\d_]+(?:'[^\W\d_]+)*")


def plain(text):
    """The words of a text as a speech recognizer gives them: lower case, no marks, numbers read out."""
    out = []
    for token in TOKEN.findall(text.lower().replace("’", "'").replace("&", " and ")):
        if token[0].isdigit():
            if not re.fullmatch(r"\d{1,3}(?:,\d{3})+", token):
                token = token.replace(",", "")
            out += integer_readings(token)[0].split()
        else:
            out.append(token)
    return out


def cut(word, vocab, longest):
    """Piece numbers of one lower-case word, by longest match from the left."""
    s, i, out = "▁" + word, 0, []
    while i < len(s):
        for j in range(min(len(s), i + longest), i, -1):
            if s[i:j] in vocab:
                out.append(vocab[s[i:j]])
                i = j
                break
        else:
            i += 1  # a character outside the piece list
    return out


class Punctuator:
    """Adds marks, capitals and digits to lower-case words. `run` is the model: a function from a list of
    piece numbers to its outputs, one array of (pieces, scores) each."""

    digits = True  # write numbers in digits where the model marks them
    window = 128  # words read at once
    context = 24  # words on each side of a window that are read but not kept

    def __init__(self, run, pieces, spellings=None):
        self.run = run
        self.vocab = {p: i + 1 for i, p in enumerate(pieces)}
        self.longest = max(map(len, pieces))
        self.spellings = spellings or {}

    @classmethod
    def load(cls, folder, onnx=False):
        """folder: the downloaded weights. onnx=True runs onnx/model.onnx with ONNX Runtime and needs no
        PyTorch; otherwise tittle.pt is used."""
        pieces = [p.rstrip("\n") for p in open(os.path.join(folder, "pieces.txt"), encoding="utf-8")]
        spellings = json.load(open(os.path.join(folder, "spellings.json"), encoding="utf-8"))
        if onnx:
            import onnxruntime

            session = onnxruntime.InferenceSession(os.path.join(folder, "onnx", "model.onnx"), providers=["CPUExecutionProvider"])
            run = lambda ids: [o[0] for o in session.run(None, {"tokens": np.array([ids], np.int64)})]
        else:
            import torch

            from tittle.model import Tittle

            ckpt = torch.load(os.path.join(folder, "tittle.pt"), map_location="cpu")
            a = ckpt["args"]
            model = Tittle(ckpt["pieces"], a["d"], a["layers"], a["heads"], a["kernel"], 0.0, numbers=bool(a.get("numbers")))
            model.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in ckpt["model"].items()})
            model.eval()

            def run(ids):
                with torch.no_grad():
                    return [o[0].numpy() for o in model(torch.tensor([ids]))]

        return cls(run, pieces, spellings)

    def scores(self, words):
        """For every word its mark scores (words, 4), case scores (words, 4) and number scores (words, 3)."""
        ids, last = [], []
        for w in words:
            ids += cut(w, self.vocab, self.longest) or [self.vocab["▁"]]
            last.append(len(ids) - 1)
        return tuple(o[last] for o in self.run(ids))

    def labels(self, words):
        """(mark, case, number) for every word; long texts are read in overlapping windows."""
        out, start = [], 0
        while len(out) < len(words):
            a = max(0, start - self.context)
            scores = self.scores(words[a : start + self.window + self.context])
            n = min(self.window, len(words) - start)
            out += zip(*(s[start - a : start - a + n].argmax(-1).tolist() for s in scores))
            start += n
        return out

    def write(self, word, mark, case):
        if case == 1:
            word = word[0].upper() + word[1:]
        elif case == 2:
            word = word.upper()
        elif case == 3:
            word = self.spellings.get(word, word[0].upper() + word[1:])
        return word + MARKS[mark]

    def join(self, words, labels, start=True):
        """Written text from words and their labels, one entry per word. start: the first word begins a
        sentence. A number said in several words is written once, in digits, at its first word; its other
        words get an empty entry. digits=False keeps numbers as words."""
        out, new, i, low = [], start, 0, 0  # low: the first word after the last number written in digits
        while i < len(words):
            mark, case = labels[i][0], labels[i][1]
            j = i + 1
            if self.digits and len(labels[i]) > 2 and labels[i][2]:
                while j < len(words) and labels[j][2] == 2:
                    j += 1
                number = None
                while j > i and (number := spoken_to_digits(words[i:j])) is None:
                    j -= 1  # the model marked more words than make a number: try a shorter run
                if number is None:
                    j = i + 1
                else:
                    high = j
                    while high < len(words) and labels[high][2] != 1:
                        high += 1
                    wider = widen(words, i, j, low, high)  # the model may have marked only a part of the number
                    if wider:
                        i, j, number = wider
                        del out[i:]
                    out += [number + MARKS[labels[j - 1][0]]] + [""] * (j - i - 1)
                    new, i, low = labels[j - 1][0] >= 2, j, j
                    continue
            out.append(self.write(words[i], mark, case or (1 if new else 0)))
            new, i = mark >= 2, j
        return out

    def close(self, words, labels):
        """Labels for a text that ends here: the last word gets a full stop or a question mark."""
        labels = [tuple(x) for x in labels]
        if words and labels[-1][0] < 2:
            mark = self.scores(words[-64:])[0]
            labels[-1] = (2 if mark[-1, 2] >= mark[-1, 3] else 3,) + labels[-1][1:]
        return labels

    def text(self, words, complete=True):
        """The words with marks, capitals and digits. words: a list of lower-case words, or a text, which is
        first reduced to its words with plain(). complete: the text starts and ends here, so the first word
        gets a capital and the last one a full stop or a question mark; pass False for a piece cut from a
        longer text."""
        if isinstance(words, str):
            words = plain(words)
        if not words:
            return ""
        labels = self.labels(words)
        if complete:
            labels = self.close(words, labels)
        return " ".join(w for w in self.join(words, labels, start=complete) if w)


def main():
    ap = argparse.ArgumentParser(description="Add punctuation, capitals and digits to lower-case text.")
    ap.add_argument("--weights", default="weights", help="folder with the downloaded weights")
    ap.add_argument("--text")
    ap.add_argument("--text-file", help="read the text from a file; without --text and --text-file it is read from standard input")
    ap.add_argument("--onnx", action="store_true", help="run the ONNX file with ONNX Runtime instead of PyTorch")
    ap.add_argument("--no-digits", action="store_true", help="keep numbers as words")
    args = ap.parse_args()
    text = args.text if args.text is not None else open(args.text_file, encoding="utf-8").read() if args.text_file else sys.stdin.read()
    p = Punctuator.load(args.weights, onnx=args.onnx)
    p.digits = not args.no_digits
    print(p.text(text))


if __name__ == "__main__":
    main()
