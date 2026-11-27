"""The same as compare_js.mjs, in Python:  python tests/compare_py.py weights tests/lines.txt [--onnx] > py.json"""
import json
import sys

from tittle.infer import Punctuator

p = Punctuator.load(sys.argv[1], onnx="--onnx" in sys.argv)
out = []
for line in open(sys.argv[2], encoding="utf-8").read().split("\n"):
    row = []
    for digits in (True, False):
        p.digits = digits
        row.append(p.text(line))
    out.append(row)
print(json.dumps(out))
