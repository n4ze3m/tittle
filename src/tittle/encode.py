"""Turns the text written by tittle.prepare into arrays for training.

Writes data/arrays/: {train,dev,test}_words.npy (word numbers), {..}_labels.npy, words.txt (the word table),
pieces.txt (4,000 word pieces), word_pieces.npy + word_offsets.npy (the pieces of every word), spellings.json
(special spellings such as iPhone). Words are cut into pieces by longest match, which is easy to repeat in any
language.

    python -m tittle.encode
"""
import collections
import glob
import json
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import sentencepiece as spm

from tittle.infer import cut

SRC, OUT = "data/text", "data/arrays"
N_PIECES = 4000


def read(path):
    table, ids = {}, {"train": [], "dev": [], "test": []}
    labels = {"train": [], "dev": [], "test": []}
    for line in open(path):
        split, _, text = line.rstrip("\n").split("\t")
        for tok in text.split():
            word, _, code = tok.rpartition(":")
            ids[split].append(table.setdefault(word, len(table)))
            labels[split].append(int(code, 16))
    words = list(table)
    counts = np.bincount(np.array(ids["train"], np.int64), minlength=len(words))
    tmp = path + ".npz"
    np.savez(tmp, **{f"{s}_ids": np.array(ids[s], np.uint32) for s in ids}, **{f"{s}_labels": np.array(labels[s], np.uint8) for s in ids})
    return tmp, words, counts


def main():
    os.makedirs(OUT, exist_ok=True)
    files = sorted(glob.glob(f"{SRC}/*.txt"))
    with ProcessPoolExecutor(8) as ex:
        parts = list(ex.map(read, files, chunksize=4))
    total = collections.Counter()
    for _, words, counts in parts:
        for w, c in zip(words, counts.tolist()):
            total[w] += c
    order = [w for w, _ in total.most_common()]
    number = {w: i for i, w in enumerate(order)}
    print("distinct words", len(order), "train words", sum(total.values()), flush=True)
    open(f"{OUT}/words.txt", "w").write("\n".join(order) + "\n")

    for split in ("train", "dev", "test"):
        ids, labels = [], []
        for tmp, words, _ in parts:
            z = np.load(tmp)
            remap = np.array([number[w] for w in words], np.uint32)
            if len(z[f"{split}_ids"]):
                ids.append(remap[z[f"{split}_ids"]])
                labels.append(z[f"{split}_labels"])
        ids, labels = np.concatenate(ids), np.concatenate(labels)
        np.save(f"{OUT}/{split}_words.npy", ids)
        np.save(f"{OUT}/{split}_labels.npy", labels)
        marks = np.bincount(labels % 16 // 4, minlength=4) / len(labels)
        cases = np.bincount(labels % 4, minlength=4) / len(labels)
        numbers = np.bincount(labels // 16, minlength=3) / len(labels)
        print(split, len(ids), "marks", marks.round(4).tolist(), "cases", cases.round(4).tolist(), "numbers", numbers.round(4).tolist(), flush=True)
    for tmp, _, _ in parts:
        os.remove(tmp)

    with open(f"{OUT}/counts.tsv", "w") as f:
        for w, c in total.most_common():
            if c >= 3:
                f.write(f"{w}\t{c}\n")
    spm.SentencePieceTrainer.train(input=f"{OUT}/counts.tsv", input_format="tsv", model_prefix=f"{OUT}/sp", vocab_size=N_PIECES,
                                   model_type="bpe", character_coverage=1.0, bos_id=-1, eos_id=-1, unk_id=0)
    sp = spm.SentencePieceProcessor(model_file=f"{OUT}/sp.model")
    pieces = [sp.id_to_piece(i) for i in range(1, sp.get_piece_size())]
    for c in "abcdefghijklmnopqrstuvwxyz'▁":
        if c not in pieces:
            pieces.append(c)
    open(f"{OUT}/pieces.txt", "w").write("\n".join(pieces) + "\n")
    vocab = {p: i + 1 for i, p in enumerate(pieces)}  # 0 is padding
    longest = max(map(len, pieces))
    flat, offsets = [], [0]
    for w in order:
        flat += cut(w, vocab, longest)
        offsets.append(len(flat))
    np.save(f"{OUT}/word_pieces.npy", np.array(flat, np.uint16))
    np.save(f"{OUT}/word_offsets.npy", np.array(offsets, np.int64))
    print("pieces", len(pieces), "pieces per word in the table", round(len(flat) / len(order), 2), flush=True)

    counts = json.load(open("data/spelling_counts.json"))
    mixed = {}
    for w, forms in counts.items():
        form, c = max(forms.items(), key=lambda x: x[1])
        if c >= 20 and c >= 0.6 * sum(forms.values()):
            mixed[w] = form
    json.dump(mixed, open(f"{OUT}/spellings.json", "w"), indent=0, sort_keys=True)
    print("special spellings", len(mixed), "ENCODEDONE", flush=True)


if __name__ == "__main__":
    main()
