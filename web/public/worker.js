// Runs the model (ONNX Runtime Web) off the main thread. Messages in: {type: "load"} and
// {type: "write", id, text, digits}. Messages out: status, ready, written (the words that were read and one
// written entry for each), error.

import * as ort from "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/ort.wasm.min.mjs";
import { Punctuator, plain, readPieces } from "./tittle.js";

ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/";
ort.env.wasm.numThreads = 1;

// Bump when the files under assets/ change, so browsers fetch them again.
const VERSION = "1";

let punctuator = null;
let queue = Promise.resolve();

const status = (text, progress) => postMessage({ type: "status", text, progress });

// Downloaded files are kept in the browser's cache storage: a second visit starts without the network.
async function download(url, label) {
  const key = `${url}?v=${VERSION}`;
  let store = null;
  try {
    store = await caches.open("tittle-" + VERSION);
    const hit = await store.match(key);
    if (hit) return new Uint8Array(await hit.arrayBuffer());
  } catch (error) { store = null; }
  const bytes = await fetchBytes(key, label);
  if (store) store.put(key, new Response(bytes)).catch(() => {});
  return bytes;
}

async function fetchBytes(url, label) {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`${url}: ${response.status}`);
  const total = Number(response.headers.get("content-length")) || 0;
  if (!response.body || !total) return new Uint8Array(await response.arrayBuffer());
  const reader = response.body.getReader();
  const chunks = [];
  let received = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    received += value.length;
    status(label, received / total);
  }
  const bytes = new Uint8Array(received);
  let offset = 0;
  for (const chunk of chunks) { bytes.set(chunk, offset); offset += chunk.length; }
  return bytes;
}

async function load() {
  const decode = (bytes) => new TextDecoder().decode(bytes);
  const [model, pieces, spellings] = await Promise.all([
    download("assets/model.onnx", "Loading the model"),
    download("assets/pieces.txt"),
    download("assets/spellings.json"),
  ]);
  status("Starting the model");
  punctuator = await Punctuator.create(ort, model, readPieces(decode(pieces)), JSON.parse(decode(spellings)));
  await punctuator.text(["hello"]);
  postMessage({ type: "ready" });
}

async function write({ id, text, digits }) {
  const started = performance.now();
  const words = plain(text);
  let entries = [];
  if (words.length) {
    const labels = await punctuator.close(words, await punctuator.labels(words));
    entries = punctuator.join(words, labels, true, digits);
  }
  postMessage({ type: "written", id, words, entries, ms: performance.now() - started });
}

onmessage = ({ data }) => {
  // The model takes one call at a time, so requests wait for each other.
  queue = queue.then(() => (data.type === "load" ? load() : write(data)))
    .catch((error) => postMessage({ type: "error", message: String(error.message || error) }));
};
