// tittle in JavaScript: commas, full stops, question marks, capitals and digits for lower-case words. A port
// of src/tittle/infer.py, plus LiveWriter for words that are still arriving (live captions).
//
// The model reads word pieces and gives, at the last piece of every word, four scores for the mark after
// the word (none, comma, full stop, question mark), four for its case (lower, Capital, UPPER, special
// spelling) and three for its part in a number written in digits (none, the first word of one, a later
// word of one). Works in a browser, a worker and Node; the caller passes in the onnxruntime module. One
// call at a time: wait for it before making the next.

import { integerReadings, spokenToDigits, widen } from "./numbers.js";

export const MARKS = ["", ",", ".", "?"];
export const FILLERS = new Set(["uh", "um", "uhm", "erm"]);

export function splitWords(text) {
  return text.split(/\s+/).filter(Boolean);
}

/** The words of a text as a speech recognizer gives them: lower case, no marks, numbers read out. */
export function plain(text) {
  const out = [];
  const tokens = text.toLowerCase().replaceAll("’", "'").replaceAll("&", " and ").match(/\d[\d,]*\d|\d|\p{L}+(?:'\p{L}+)*/gu) ?? [];
  for (let token of tokens) {
    if (/\d/.test(token[0])) {
      if (!/^\d{1,3}(?:,\d{3})+$/.test(token)) token = token.replaceAll(",", "");
      out.push(...integerReadings(token)[0].split(" "));
    } else out.push(token);
  }
  return out;
}

/** The words without uh, um, uhm, erm. */
export function dropFillers(words) {
  return words.filter((w) => !FILLERS.has(w));
}

/** Lines of pieces.txt; the piece number is the line index plus one. */
export function readPieces(text) {
  const lines = text.replaceAll("\r\n", "\n").split("\n");
  if (lines.at(-1) === "") lines.pop();
  return lines;
}

/** Piece numbers of one lower-case word, by longest match from the left. vocab: Map from piece to number. */
export function cut(word, vocab, longest) {
  const s = Array.from("▁" + word);
  const out = [];
  let i = 0;
  while (i < s.length) {
    let j = Math.min(s.length, i + longest);
    for (; j > i; j--) {
      const id = vocab.get(s.slice(i, j).join(""));
      if (id !== undefined) {
        out.push(id);
        break;
      }
    }
    i = j > i ? j : i + 1;
  }
  return out;
}

function capital(word) {
  const [first] = word;
  return first.toUpperCase() + word.slice(first.length);
}

function best(scores, row, size = 4) {
  let top = 0;
  for (let k = 1; k < size; k++) if (scores[row * size + k] > scores[row * size + top]) top = k;
  return top;
}

export class Punctuator {
  /** pieces: array from readPieces. spellings: object, lower-case word -> special spelling. */
  constructor(ort, session, pieces, spellings = {}) {
    this.ort = ort;
    this.session = session;
    this.vocab = new Map(pieces.map((p, i) => [p, i + 1]));
    this.longest = Math.max(...pieces.map((p) => Array.from(p).length));
    this.spellings = new Map(Object.entries(spellings));
    this.digits = true; // write numbers in digits when the model marks them (needs a model that knows numbers)
    this.window = 128; // words read at once
    this.context = 24; // words on each side of a window that are read but not kept
  }

  /** model: bytes (Uint8Array) of onnx/model.onnx. */
  static async create(ort, model, pieces, spellings) {
    const session = await ort.InferenceSession.create(model, { executionProviders: ["wasm"] });
    return new Punctuator(ort, session, pieces, spellings);
  }

  /**
   * Scores (words x 4, row after row) for the mark after each word and for its case and, when the model
   * knows numbers, `number` (words x 3) for its part in a number.
   */
  async scores(words) {
    const ids = [];
    const last = [];
    const whole = this.vocab.get("▁");
    for (const w of words) {
      const pieces = cut(w, this.vocab, this.longest);
      if (pieces.length) ids.push(...pieces);
      else ids.push(whole);
      last.push(ids.length - 1);
    }
    const tokens = new this.ort.Tensor("int64", BigInt64Array.from(ids, BigInt), [1, ids.length]);
    const out = await this.session.run({ tokens });
    const mark = new Float32Array(words.length * 4);
    const cas = new Float32Array(words.length * 4);
    const number = out.number ? new Float32Array(words.length * 3) : null;
    last.forEach((at, w) => {
      for (let k = 0; k < 4; k++) {
        mark[w * 4 + k] = out.mark.data[at * 4 + k];
        cas[w * 4 + k] = out.case.data[at * 4 + k];
      }
      if (number) for (let k = 0; k < 3; k++) number[w * 3 + k] = out.number.data[at * 3 + k];
    });
    return { mark, case: cas, number };
  }

  /**
   * [mark, case] numbers for every word, or [mark, case, number] when the model knows numbers; long texts
   * are read in overlapping windows.
   */
  async labels(words) {
    const out = [];
    let start = 0;
    while (out.length < words.length) {
      const a = Math.max(0, start - this.context);
      const scores = await this.scores(words.slice(a, start + this.window + this.context));
      const n = Math.min(this.window, words.length - start);
      for (let i = start - a; i < start - a + n; i++) {
        const label = [best(scores.mark, i), best(scores.case, i)];
        if (scores.number) label.push(best(scores.number, i, 3));
        out.push(label);
      }
      start += n;
    }
    return out;
  }

  write(word, mark, cas) {
    if (cas === 1) word = capital(word);
    else if (cas === 2) word = word.toUpperCase();
    else if (cas === 3) word = this.spellings.get(word) ?? capital(word);
    return word + MARKS[mark];
  }

  /**
   * Written text from words and their labels, one entry per word. start: the first word begins a sentence.
   * A number said in several words is written once, in digits, at its first word; its other words get an
   * empty entry. digits false keeps numbers as words.
   */
  join(words, labels, start = true, digits = this.digits) {
    const out = [];
    let fresh = start;
    let i = 0;
    let low = 0; // the first word after the last number written in digits
    while (i < words.length) {
      const [mark, cas] = labels[i];
      if (digits && labels[i][2]) {
        let j = i + 1;
        while (j < words.length && labels[j][2] === 2) j++;
        let number = null;
        // the model may have marked more words than make a number: try shorter and shorter runs
        while (j > i && (number = spokenToDigits(words.slice(i, j))) === null) j--;
        if (number !== null) {
          let high = j;
          while (high < words.length && labels[high][2] !== 1) high++;
          // or only a part of the number: look at the number words around the run
          const wider = widen(words, i, j, low, high);
          if (wider) {
            [i, j, number] = wider;
            out.length = i;
          }
          const end = labels[j - 1][0];
          out.push(number + MARKS[end]);
          for (let k = i + 1; k < j; k++) out.push("");
          fresh = end >= 2;
          i = j;
          low = j;
          continue;
        }
      }
      out.push(this.write(words[i], mark, cas || (fresh ? 1 : 0)));
      fresh = mark >= 2;
      i++;
    }
    return out;
  }

  /** Labels for a text that ends here: the last word gets a full stop or a question mark. */
  async close(words, labels) {
    labels = labels.map((x) => [...x]);
    if (words.length && labels.at(-1)[0] < 2) {
      const { mark } = await this.scores(words.slice(-64));
      const row = (Math.min(words.length, 64) - 1) * 4;
      labels.at(-1)[0] = mark[row + 2] >= mark[row + 3] ? 2 : 3;
    }
    return labels;
  }

  /**
   * The words with marks and capitals. complete: the text starts and ends here, so the first word gets a
   * capital and the last one a full stop or a question mark; false for a piece cut from a longer text.
   */
  async text(words, complete = true, digits = this.digits) {
    if (!words.length) return "";
    let labels = await this.labels(words);
    if (complete) labels = await this.close(words, labels);
    return this.join(words, labels, complete, digits).filter(Boolean).join(" ");
  }
}


/**
 * Written text for words that are still arriving, as in live captions. Give it, after every pass of the
 * recognizer, the text that became final and the text after it that may still change.
 *
 * The last final word may still grow, so it is not fixed. A word's marks are fixed once `ahead` more final
 * words follow it; fixed text never changes. The words after it get fresh marks on every update. At most
 * the last `back` fixed words are read again as context. Words that are no longer needed are forgotten,
 * so it can run for hours.
 *
 * Numbers: a run of number words is written in digits only when it can no longer grow. In the fixed text
 * that is when the word after the run has fixed marks too and is no part of the number; until then the
 * run's words are held back and shown, as words, with the text that may still change. So fixed text never
 * goes from "20" to "2026". In the text that may still change a run is in digits once the word after it is
 * final and no part of the number. A run of MAX_RUN words is closed where it stands. A number of which the
 * model marked only a part is not repaired here as it is in join().
 *
 * drop: leave out uh, um, uhm, erm before the model reads the words. digits: false keeps numbers as words.
 */
const MAX_RUN = 24;

export class LiveWriter {
  constructor(punctuator, { ahead = 4, back = 48, drop = false, digits = true } = {}) {
    this.p = punctuator;
    this.ahead = ahead;
    this.back = back;
    this.drop = drop;
    this.digits = digits;
    this.kept = []; // final words that can no longer grow (fillers already left out), from word number `base` on
    this.base = 0;
    this.last = ""; // the last final word
    this.fixed = 0; // words whose marks are fixed
    this.out = 0; // words whose text was given out as fixed; behind `fixed` only while a number is held back
    this.held = []; // labels of the words from `out` to `fixed`
    this.fresh = true; // word number `out` begins a sentence
    this.seen = null; // pending text and answer of the last update
  }

  keep(word) {
    return !(this.drop && FILLERS.has(word));
  }

  /**
   * Written entries for the words from number `from` on; labels[k] belongs to word from + k and words[0]
   * is word number this.base. A number run is written in digits when the word after it is before `limit`.
   * A run that reaches `limit`: with hold the walk stops in front of it, else its words stay words.
   * Returns { out, at, fresh }: the entries, the number of the first word not written, and whether that
   * word begins a sentence.
   */
  walk(words, labels, from, limit, hold, fresh) {
    const { p, base } = this;
    const to = from + labels.length;
    const out = [];
    let i = from;
    while (i < to) {
      const [mark, cas, number] = labels[i - from];
      if (this.digits && number) {
        let j = i + 1;
        while (j < to && labels[j - from][2] === 2) j++;
        if (j >= limit && !(hold && j - i >= MAX_RUN)) {
          if (hold) break;
          for (; i < j; i++) {
            const [m, c] = labels[i - from];
            out.push(p.write(words[i - base], m, c || (fresh ? 1 : 0)));
            fresh = m >= 2;
          }
          continue;
        }
        let digits = null;
        while (j > i && (digits = spokenToDigits(words.slice(i - base, j - base))) === null) j--;
        if (digits !== null) {
          const end = labels[j - 1 - from][0];
          out.push(digits + MARKS[end]);
          fresh = end >= 2;
          i = j;
          continue;
        }
      }
      out.push(p.write(words[i - base], mark, cas || (fresh ? 1 : 0)));
      fresh = mark >= 2;
      i++;
    }
    return { out, at: i, fresh };
  }

  /**
   * finalAdd: text that became final since the last update. pending: the text after all final text.
   * done: the audio has ended; everything is fixed and the last word gets its closing mark.
   * Returns { fixedAdd, rest, ms }: fixedAdd is added to the fixed text and never taken back; rest replaces
   * the not-yet-fixed text behind it. Both begin with a space where one belongs.
   */
  async update(finalAdd, pending, done = false) {
    if (!done && !finalAdd && this.seen?.pending === pending) return { fixedAdd: "", rest: this.seen.rest, ms: 0 };
    const started = performance.now();
    const parts = (this.last + finalAdd).split(" ");
    this.last = parts.pop();
    for (const w of parts) if (w && this.keep(w)) this.kept.push(w);

    const { p, base } = this;
    const finals = this.last && this.keep(this.last) ? [...this.kept, this.last] : this.kept;
    const words = done ? finals : [...this.kept, ...splitWords(this.last + pending).filter((w) => this.keep(w))];
    const fixed = (done ? finals : finals.slice(0, -1)).slice(0, words.length);
    const n = base + fixed.length - (done ? 0 : this.ahead);
    if (n > this.fixed) {
      const a = Math.max(0, this.fixed - this.back);
      this.held.push(...(await p.labels(fixed.slice(a - base))).slice(this.fixed - a, n - a));
      this.fixed = n;
    }
    let after = []; // labels of the words whose marks are not fixed
    if (base + words.length > this.fixed) {
      const a = Math.max(0, this.fixed - this.back);
      after = (await p.labels(words.slice(a - base))).slice(this.fixed - a);
    }
    if (done && this.held.length + after.length) {
      const closed = await p.close(words, [...this.held, ...after]);
      this.held = closed.slice(0, this.held.length);
      after = closed.slice(this.held.length);
    }

    const began = this.out > 0;
    const first = this.walk(words, this.held, this.out, done ? Infinity : this.fixed, true, this.fresh);
    this.held.splice(0, first.at - this.out);
    this.out = first.at;
    this.fresh = first.fresh;
    const second = this.walk(words, [...this.held, ...after], this.out, done ? Infinity : base + fixed.length, false, this.fresh);
    const text = (entries, space) => {
      const shown = entries.filter(Boolean);
      return shown.length ? (space ? " " : "") + shown.join(" ") : "";
    };
    const fixedAdd = text(first.out, began);
    const rest = text(second.out, this.out > 0);

    const gone = Math.min(this.kept.length, Math.max(0, Math.min(this.out, this.fixed - Math.max(this.back, 64)) - base));
    if (gone > 0) {
      this.kept.splice(0, gone);
      this.base += gone;
    }
    this.seen = { pending, rest };
    return { fixedAdd, rest, ms: performance.now() - started };
  }
}
