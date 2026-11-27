// Writes what the JavaScript port makes of every line of a file, as JSON, to compare with Python:
//   node tests/compare_js.mjs weights tests/lines.txt > js.json
// Needs `npm install onnxruntime-web` in the folder it is run from.
import fs from "node:fs";
import * as ort from "onnxruntime-web";
import { Punctuator, plain, readPieces } from "../web/public/tittle.js";

const [folder, lines] = process.argv.slice(2);
ort.env.wasm.numThreads = 1;
const p = await Punctuator.create(ort, fs.readFileSync(`${folder}/onnx/model.onnx`),
  readPieces(fs.readFileSync(`${folder}/pieces.txt`, "utf8")), JSON.parse(fs.readFileSync(`${folder}/spellings.json`, "utf8")));
const out = [];
for (const line of fs.readFileSync(lines, "utf8").split("\n")) out.push([await p.text(plain(line)), await p.text(plain(line), true, false)]);
console.log(JSON.stringify(out));
