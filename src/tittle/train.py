"""Trains the model on the arrays written by tittle.encode.

    python -m tittle.train --out runs/NAME --numbers
"""
import argparse
import json
import math
import os
import queue
import threading
import time

import numpy as np
import torch
import torch.nn.functional as F

from tittle.model import Tittle

A = "data/arrays"


class Data:
    def __init__(self, split):
        self.words = np.load(f"{A}/{split}_words.npy")
        self.labels = np.load(f"{A}/{split}_labels.npy")
        self.pieces = np.load(f"{A}/word_pieces.npy").astype(np.int64)
        self.offsets = np.load(f"{A}/word_offsets.npy")
        table = [w.rstrip("\n") for w in open(f"{A}/words.txt")]
        number = {w: i for i, w in enumerate(table)}
        self.fillers = np.array([number[w] for w in ("uh", "um") if w in number], np.int64)

    def tokens(self, words):
        """words: (B, L) word numbers. Returns padded piece numbers (B, T) and the place of each word's last piece."""
        start, length = self.offsets[words], self.offsets[words + 1] - self.offsets[words]
        ends = np.cumsum(length, axis=1)
        width = int(ends[:, -1].max())
        out = np.zeros((len(words), width), np.int64)
        for b in range(len(words)):
            n = int(ends[b, -1])
            shift = np.repeat(start[b] - (ends[b] - length[b]), length[b])
            out[b, :n] = self.pieces[shift + np.arange(n)]
        return out, ends - 1

    def batch(self, rng, size, length, noise):
        at = rng.integers(0, len(self.words) - length - 1, size)
        index = at[:, None] + np.arange(length)[None]
        words, labels = self.words[index].astype(np.int64), self.labels[index].astype(np.int64)
        marks, cases, numbers = labels % 16 // 4, labels % 4, labels // 16
        if noise:
            # Wrong words, as the recognizer makes them: the mark stays, the case is not scored.
            swap = rng.random(words.shape) < noise
            words[swap] = self.words[rng.integers(0, len(self.words), int(swap.sum()))]
            cases[swap] = -100
            numbers[swap] = -100
            # Spoken fillers, which written captions leave out.
            if len(self.fillers):
                for b in range(size):
                    where = np.flatnonzero(rng.random(length) < noise / 2)
                    if len(where):
                        words[b] = np.insert(words[b], where, rng.choice(self.fillers, len(where)))[:length]
                        marks[b] = np.insert(marks[b], where, 0)[:length]
                        cases[b] = np.insert(cases[b], where, 0)[:length]
                        numbers[b] = np.insert(numbers[b], where, 0)[:length]
        tokens, last = self.tokens(words)
        return tuple(torch.from_numpy(x) for x in (tokens, last, marks, cases, numbers))

    def fixed(self, limit, length):
        n = min(limit, len(self.words)) // length
        words = np.asarray(self.words[: n * length], np.int64).reshape(n, length)
        labels = np.asarray(self.labels[: n * length], np.int64).reshape(n, length)
        return words, labels


def scores(model, data, device, limit=300000, length=96, size=256):
    words, labels = data.fixed(limit, length)
    model.eval()
    pm, pc, pn = [], [], []
    with torch.no_grad():
        for i in range(0, len(words), size):
            tokens, last = data.tokens(words[i : i + size])
            mark, case, *number = model(torch.from_numpy(tokens).to(device))
            last = torch.from_numpy(last).to(device)
            pm.append(mark.gather(1, last[..., None].expand(-1, -1, 4)).argmax(-1))
            pc.append(case.gather(1, last[..., None].expand(-1, -1, 4)).argmax(-1))
            if number:
                pn.append(number[0].gather(1, last[..., None].expand(-1, -1, 3)).argmax(-1))
    model.train()
    pm, pc = torch.cat(pm).cpu().numpy().ravel(), torch.cat(pc).cpu().numpy().ravel()
    tm, tc = labels.ravel() % 16 // 4, labels.ravel() % 4
    groups = [("mark", pm, tm, ("comma", "stop", "question")), ("case", pc, tc, ("capital", "upper", "special"))]
    if pn:
        groups.append(("number", torch.cat(pn).cpu().numpy().ravel(), labels.ravel() // 16, ("number start", "number rest")))
    out = {}
    for name, pred, true, kinds in groups:
        for k, kind in enumerate(kinds, 1):
            hit = int(((pred == k) & (true == k)).sum())
            p, r = hit / max(1, int((pred == k).sum())), hit / max(1, int((true == k).sum()))
            out[kind] = {"precision": round(100 * p, 1), "recall": round(100 * r, 1), "f1": round(200 * p * r / max(1e-9, p + r), 1)}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--d", type=int, default=128)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--kernel", type=int, default=7)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--steps", type=int, default=40000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--length", type=int, default=96, help="words per training piece")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--warmup", type=int, default=1000)
    ap.add_argument("--noise", type=float, default=0.03)
    ap.add_argument("--eval-every", type=int, default=2000)
    ap.add_argument("--numbers", action="store_true", help="also learn which words are numbers written in digits")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--loaders", type=int, default=3)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    torch.manual_seed(0)

    train, dev = Data("train"), Data("dev")
    n_pieces = sum(1 for _ in open(f"{A}/pieces.txt"))
    model = Tittle(n_pieces, args.d, args.layers, args.heads, args.kernel, args.dropout, numbers=args.numbers).to(args.device)
    print("parameters", sum(p.numel() for p in model.parameters()), flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01, betas=(0.9, 0.98))
    step = 0
    last = f"{args.out}/last.pt"
    if args.resume and os.path.exists(last):
        ckpt = torch.load(last, map_location="cpu")
        model.load_state_dict(ckpt["model"])
        opt.load_state_dict(ckpt["opt"])
        step = ckpt["step"]
        print("resumed at", step, flush=True)

    batches = queue.Queue(16)

    def feed(seed):
        rng = np.random.default_rng(seed)
        while True:
            batches.put(train.batch(rng, args.batch, args.length, args.noise))

    for i in range(args.loaders):
        threading.Thread(target=feed, args=(1000 * step + i,), daemon=True).start()

    began, seen, total = time.time(), 0, 0.0
    while step < args.steps:
        tokens, where, marks, cases, numbers = (x.to(args.device, non_blocking=True) for x in batches.get())
        lr = args.lr * min(1.0, (step + 1) / args.warmup) * (0.5 * (1 + math.cos(math.pi * step / args.steps)) * 0.98 + 0.02)
        for g in opt.param_groups:
            g["lr"] = lr
        mark, case, *number = model(tokens)
        pick = where[..., None].expand(-1, -1, 4)
        loss = F.cross_entropy(mark.gather(1, pick).flatten(0, 1), marks.flatten()) + F.cross_entropy(
            case.gather(1, pick).flatten(0, 1), cases.flatten(), ignore_index=-100
        )
        if number:
            loss = loss + F.cross_entropy(number[0].gather(1, pick[..., :3]).flatten(0, 1), numbers.flatten(), ignore_index=-100)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        step += 1
        seen += 1
        total += loss.item()
        if step % 200 == 0:
            print(f"step {step} loss {total / seen:.4f} lr {lr:.2e} {seen / (time.time() - began):.2f} steps/s", flush=True)
            began, seen, total = time.time(), 0, 0.0
        if step % args.eval_every == 0 or step == args.steps:
            s = scores(model, dev, args.device)
            print("DEV", step, json.dumps(s), flush=True)
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "step": step, "args": vars(args), "pieces": n_pieces, "dev": s}, last + ".tmp")
            os.replace(last + ".tmp", last)
            began = time.time()
    print("TRAINDONE", flush=True)


if __name__ == "__main__":
    main()
