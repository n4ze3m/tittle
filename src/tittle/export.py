"""Writes the release files from a training checkpoint: tittle.pt (weights only, 16-bit), onnx/model.onnx,
config.json, the piece list and the special spellings.

    python -m tittle.export runs/NAME/last.pt weights
"""
import json
import os
import shutil
import sys

import numpy as np
import torch

from tittle.model import Tittle

src, out = sys.argv[1], sys.argv[2]
os.makedirs(f"{out}/onnx", exist_ok=True)
ckpt = torch.load(src, map_location="cpu")
a = ckpt["args"]
keep = {k: a[k] for k in ("d", "layers", "heads", "kernel")} | {"numbers": bool(a.get("numbers"))}
torch.save({"model": {k: v.half() if v.is_floating_point() else v for k, v in ckpt["model"].items()}, "args": keep, "pieces": ckpt["pieces"]}, f"{out}/tittle.pt")
shutil.copy("data/arrays/pieces.txt", f"{out}/pieces.txt")
shutil.copy("data/arrays/spellings.json", f"{out}/spellings.json")
config = keep | {"pieces": ckpt["pieces"], "marks": ["", ",", ".", "?"], "cases": ["lower", "capital", "upper", "special"],
                 "numbers_labels": ["none", "first", "later"], "window": 128, "context": 24}
json.dump(config, open(f"{out}/config.json", "w"), indent=1)
model = Tittle(ckpt["pieces"], dropout=0.0, **keep).eval()
model.load_state_dict(ckpt["model"])
tokens = torch.randint(1, ckpt["pieces"], (1, 57))
names = ["mark", "case"] + (["number"] if keep["numbers"] else [])
torch.onnx.export(model, (tokens,), f"{out}/onnx/model.onnx", input_names=["tokens"], output_names=names,
                  dynamic_axes={"tokens": {1: "t"}} | {n: {1: "t"} for n in names}, opset_version=17, dynamo=False)
import onnxruntime as ort

sess = ort.InferenceSession(f"{out}/onnx/model.onnx", providers=["CPUExecutionProvider"])
worst = 0.0
for t in (1, 9, 57, 200, 400):
    x = torch.randint(1, ckpt["pieces"], (1, t))
    with torch.no_grad():
        ours = model(x)
    theirs = sess.run(None, {"tokens": x.numpy()})
    worst = max([worst] + [float(np.abs(o - m.numpy()).max()) for o, m in zip(theirs, ours)])
print("largest ONNX difference", worst)
print({f: os.path.getsize(f"{out}/{f}") for f in ("tittle.pt", "onnx/model.onnx", "pieces.txt", "spellings.json", "config.json")})
