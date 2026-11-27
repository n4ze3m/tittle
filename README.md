# tittle

tittle is a small model that puts punctuation, capitals and digits back into
the lower-case words a speech recognizer gives you. It has 2M parameters, is an
8 MB file, and runs on a CPU or in the browser.

```
okay so i was born in nineteen eighty four and i still use an iphone every day is that strange
Okay, so I was born in 1984 and I still use an iPhone every day. Is that strange?
```

[Demo](https://tittle.n4ze3m.com) · [Weights](https://huggingface.co/n4ze3m/tittle)

A tittle is the dot on an i: the smallest mark in writing.

## Features

- **Small**: 2,039,691 parameters, 8 MB as ONNX, 4 MB as 16-bit PyTorch weights.
- **Fast**: about 14,000 words a second on one CPU thread.
- **Three jobs in one pass**: marks (comma, full stop, question mark), capitals
  (Capital, UPPER, and special spellings such as iPhone), and numbers in digits.
- **Works on live text**: marks can be fixed a few words behind the speaker.
- **Runs anywhere**: PyTorch, ONNX Runtime, and ONNX Runtime Web. The
  JavaScript port gives the same text as the Python code.
- **Open**: code, weights and training recipe. Trained from scratch.

## Install

```bash
git clone https://github.com/n4ze3m/tittle.git
cd tittle
pip install -e ".[torch]"
hf download n4ze3m/tittle --local-dir weights
```

Without PyTorch: `pip install -e ".[onnx]"` and add `--onnx` to the command
below.

## Usage

```bash
python -m tittle.infer --weights weights \
  --text "we shipped it in twenty twenty six and it cost ten dollars a month"
```

```
We shipped it in 2026 and it cost ten dollars a month.
```

| Option | Meaning |
|---|---|
| `--text` | The words. Without it, and without `--text-file`, they are read from standard input |
| `--text-file` | Read the words from a file |
| `--onnx` | Run `onnx/model.onnx` with ONNX Runtime instead of PyTorch |
| `--no-digits` | Keep numbers as words |

Text of any length works; it is read in overlapping windows of 128 words.
Marks, capitals and digits that are already in the text are taken out first,
so the model always starts from plain words.

In Python:

```python
from tittle.infer import Punctuator

p = Punctuator.load("weights")            # onnx=True needs no PyTorch
p.text("what time is the meeting in new york tomorrow")
# 'What time is the meeting in New York tomorrow?'

# A piece cut from a longer text: no capital is forced at the start, no closing mark at the end.
p.text(["and", "then", "she", "left"], complete=False)
```

## JavaScript

`web/public/tittle.js` and `web/public/numbers.js` are the same code for the
browser and Node, on top of `onnxruntime-web`.

```js
import * as ort from "onnxruntime-web";
import { Punctuator, plain, readPieces } from "./tittle.js";

const p = await Punctuator.create(ort, modelBytes, readPieces(piecesText), spellings);
await p.text(plain("okay so i was born in nineteen eighty four"));
// "Okay, so I was born in 1984."
```

For captions that are still arriving, `LiveWriter` in the same file takes the
recognizer's final and not-yet-final words after every pass. Text it has given
out as fixed never changes, and a number is written in digits only when it can
no longer grow, so "20" never turns into "2026" on screen.

## Web demo

The [demo](https://tittle.n4ze3m.com) runs the model in the browser and writes
as you type. Its source is in `web/`.

```bash
cd web
bash fetch_assets.sh
npx wrangler dev
```

## How numbers work

The model only decides which words are a number that should be in digits. The
digits themselves come from a small set of rules in `tittle/numbers.py`, and a
run of words is converted only if the digits, read back, give the same words
again. So the model cannot invent a number: when in doubt the words stay.

| Words the model marked | What the rules write |
|---|---|
| nineteen eighty four | 1984 |
| twenty oh five | 2005 |
| one hundred and fifty | 150 |
| three hundred thousand | 300,000 |
| five or six | five or six (not one number) |
| ten dollars | 10 dollars (only "ten" is a number) |

## Training

```bash
pip install -e ".[train]"
python -m tittle.prepare          # downloads captions, writes data/text
python -m tittle.encode           # word pieces and arrays, writes data/arrays
python -m tittle.train --out runs/NAME --numbers --batch 256 --steps 50000
python -m tittle.export runs/NAME/last.pt weights
python -m tittle.evaluate weights
```

The training text is the manual English captions of
[YODAS](https://huggingface.co/datasets/espnet/yodas), about 140 million words
after filtering. The released weights took 1 hour 45 minutes on one RTX 3090,
which cost $0.42. More is in the
[model card](https://huggingface.co/n4ze3m/tittle).

## Tests

```bash
PYTHONPATH=src python -m unittest discover -s tests
```

## Limits

- English only.
- Commas are the weakest mark. The captions it learned from disagree with each
  other about commas, and so does the model.
- Three marks only: comma, full stop, question mark. No exclamation marks,
  colons, quotation marks or dashes.
- Whole numbers only. Money, decimals, percentages, times and ordinals stay as
  words, and so do most single numbers below ten.
- Large round numbers come out in full: "forty million" is written 40,000,000.
- It was trained on video captions, so it suits speech better than formal
  writing.

## Support

It cost less than a coffee to train. If you like it, you can buy me one:
https://ko-fi.com/n4ze3m

## License

Apache-2.0 for code and weights. The model was trained on captions from
[YODAS](https://huggingface.co/datasets/espnet/yodas), which is CC BY 3.0.

## Citation

```bibtex
@software{nazeem2026tittle,
  author = {Nazeem, Muhammed},
  title  = {tittle: a 2M-parameter model for punctuation, capitals and digits in speech transcripts},
  year   = {2026},
  url    = {https://huggingface.co/n4ze3m/tittle}
}
```
