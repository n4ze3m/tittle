"""Scores the model on the held-out videos, with full context and with only a few words of look-ahead (as in
live captions), and prints some examples. A second argument names a file of lower-case lines to write out.

    python -m tittle.evaluate weights
"""
import json
import sys

import numpy as np

from tittle.infer import Punctuator

A = "data/arrays"
KINDS = (("comma", 0, 1), ("stop", 0, 2), ("question", 0, 3), ("capital", 1, 1), ("upper", 1, 2), ("special", 1, 3))


def f1(pred, true, k):
    hit = int(((pred == k) & (true == k)).sum())
    p, r = hit / max(1, int((pred == k).sum())), hit / max(1, int((true == k).sum()))
    return f"{100 * p:.1f} / {100 * r:.1f} / {200 * p * r / max(1e-9, p + r):.1f}"


def main():
    p = Punctuator.load(sys.argv[1])
    table = [w.rstrip("\n") for w in open(f"{A}/words.txt")]
    ids = np.load(f"{A}/test_words.npy")[:200000]
    labels = np.load(f"{A}/test_labels.npy")[:200000].astype(np.int64)
    words = [table[i] for i in ids]
    true = (labels % 16 // 4, labels % 4, labels // 16)

    full = np.array(p.labels(words))
    kinds = KINDS + ((("number start", 2, 1), ("number rest", 2, 2)) if full.shape[1] > 2 else ())
    print("full context: precision / recall / F1")
    for name, which, k in kinds:
        print(f"  {name:12s} {f1(full[:, which], true[which], k)}")
    if full.shape[1] > 2:
        def spans(tags):  # (first word, word after the last) of every number
            out, i = set(), 0
            while i < len(tags):
                if tags[i] == 1:
                    j = i + 1
                    while j < len(tags) and tags[j] == 2:
                        j += 1
                    out.add((i, j))
                    i = j
                else:
                    i += 1
            return out
        want, got = spans(true[2]), spans(full[:, 2])
        small = {s for s in want if s[1] - s[0] == 1 and words[s[0]] in "zero one two three four five six seven eight nine".split()}
        print(f"whole numbers: {len(want)} in the captions, {len(got)} marked by the model, {len(want & got)} the same;"
              f" found {100 * len(want & got) / max(1, len(want)):.1f}%, right when marked {100 * len(want & got) / max(1, len(got)):.1f}%")
        print(f"  of them one word below ten: {len(small)} in the captions, found {100 * len(small & got) / max(1, len(small)):.1f}%;"
              f" all others: found {100 * len((want - small) & got) / max(1, len(want - small)):.1f}%")

    span, ahead = 64, (0, 1, 2, 4, 8, 16)
    got = {k: ([], [], []) for k in ahead}
    for start in range(0, len(words) - span, 16):
        mark, case, *_ = p.scores(words[start : start + span])
        for k in ahead:
            i = span - 1 - k
            got[k][0].append(int(mark[i].argmax()))
            got[k][1].append(int(case[i].argmax()))
            got[k][2].append(start + i)
    print("look-ahead in words: F1 for comma, stop, question, capital")
    for k in ahead:
        at = np.array(got[k][2])
        pm, pc = np.array(got[k][0]), np.array(got[k][1])
        row = [f1(pm, true[0][at], 1), f1(pm, true[0][at], 2), f1(pm, true[0][at], 3), f1(pc, true[1][at], 1)]
        print(f"  {k:2d}  " + "   ".join(r.split(" / ")[2] for r in row))

    print("examples (model, then the caption as written)")
    for start in (0, 5000, 20000, 60000, 120000):
        w = words[start : start + 60]
        print("  MODEL:", p.text(w, complete=False))
        truth = list(zip(*(t[start : start + 60].tolist() for t in true)))
        print("  TRUTH:", " ".join(x for x in p.join(w, truth, start=False) if x))
    if len(sys.argv) > 2:
        for line in open(sys.argv[2]):
            print("  ", p.text(line.split()))


if __name__ == "__main__":
    main()
