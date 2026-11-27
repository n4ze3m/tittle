// Whole numbers between digits and spoken words: a port of src/tittle/numbers.py.
//
//   spokenToDigits(["twenty", "twenty", "six"])  ->  "2026"
//   spokenToDigits(["twelve", "thousand", "five", "hundred"])  ->  "12,500"
//   spokenToDigits(["ten", "dollars"])  ->  null
//
// A run of words is turned into digits only if the digits, read back by integerReadings, give the same
// words again. Counts are kept as BigInt, as Python keeps them as whole numbers of any size.

const ONES = ("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen " +
  "sixteen seventeen eighteen nineteen").split(" ");
const TENS = "zero ten twenty thirty forty fifty sixty seventy eighty ninety".split(" ");
const SCALES = [[10n ** 12n, "trillion"], [10n ** 9n, "billion"], [10n ** 6n, "million"], [1000n, "thousand"]];

function belowHundred(n) {
  return n < 20 ? ONES[n] : TENS[Math.floor(n / 10)] + (n % 10 === 0 ? "" : " " + ONES[n % 10]);
}

function belowThousand(n, withAnd) {
  const hundreds = Math.floor(n / 100);
  const rest = n % 100;
  const parts = hundreds ? [ONES[hundreds] + " hundred"] : [];
  if (rest) parts.push((hundreds && withAnd ? "and " : "") + belowHundred(rest));
  return parts.join(" ");
}

/** n: BigInt below 10 ** 15. */
function cardinal(n, withAnd = false) {
  if (n === 0n) return "zero";
  const parts = [];
  for (const [value, name] of SCALES) {
    const count = n / value;
    n %= value;
    if (count) parts.push(belowThousand(Number(count), withAnd) + " " + name);
  }
  if (n) parts.push((parts.length && n < 100n && withAnd ? "and " : "") + belowThousand(Number(n), withAnd));
  return parts.join(" ");
}

function spellDigits(s) {
  return Array.from(s, (c) => ONES[Number(c)]).join(" ");
}

function unique(items) {
  return [...new Set(items.filter(Boolean))];
}

function yearReadings(n) {
  const century = Math.floor(n / 100);
  const rest = n % 100;
  if (rest === 0) return century % 10 === 0 ? [cardinal(BigInt(n))] : [belowHundred(century) + " hundred"];
  if (rest < 10) {
    if (century === 20) return [`two thousand ${ONES[rest]}`, `two thousand and ${ONES[rest]}`, `twenty oh ${ONES[rest]}`];
    return [`${belowHundred(century)} oh ${ONES[rest]}`];
  }
  const out = [`${belowHundred(century)} ${belowHundred(rest)}`];
  if (century === 20) out.push(`two thousand ${belowHundred(rest)}`, `two thousand and ${belowHundred(rest)}`);
  return out;
}

/** Every way the digits may be said, most likely first. s: digits, possibly with thousands commas. */
export function integerReadings(s) {
  const plain = s.replaceAll(",", "");
  if (plain.length > 15) return [spellDigits(plain)];
  const big = BigInt(plain);
  const n = Number(big);
  const commas = s.includes(",");
  let out = [];
  if (!commas && plain.length === 4 && n >= 1100 && n <= 2099) out = yearReadings(n);
  out.push(cardinal(big), cardinal(big, true));
  if (!commas && (plain.length === 3 || plain.length === 4) && plain[0] !== "0" && n % 100 >= 10) {
    out.push(`${belowHundred(Math.floor(n / 100))} ${belowHundred(n % 100)}`);
  }
  if ((plain[0] === "0" && plain.length > 1) || (!commas && plain.length >= 7)) {
    if (plain[0] === "0") out.unshift(spellDigits(plain));
    else out.push(spellDigits(plain));
  }
  return unique(out);
}

const VALUE = new Map([...ONES.map((w, i) => [w, BigInt(i)]), ...TENS.map((w, i) => [w, BigInt(10 * i)]).slice(2)]);
const SCALE = new Map(SCALES.map(([value, name]) => [name, value]));

/** The value (BigInt) of a plain count such as "three hundred and five thousand", or null. */
function count(words) {
  let total = 0n;
  let cur = 0n;
  for (const w of words) {
    if (w === "and") continue;
    if (VALUE.has(w)) cur += VALUE.get(w);
    else if (w === "hundred") cur = (cur || 1n) * 100n;
    else if (SCALE.has(w)) {
      total += (cur || 1n) * SCALE.get(w);
      cur = 0n;
    } else return null;
  }
  return total + cur;
}

function withCommas(n) {
  return n.toString().replace(/\B(?=(\d{3})+$)/g, ",");
}

/**
 * The digits of one spoken whole number, or null when the words are not a number that integerReadings
 * would have read out that way. Counts from 10,000 up get commas. words: array, at least one word.
 */
export function spokenToDigits(words) {
  const text = words.join(" ");
  const tries = [];
  const n = count(words);
  if (n !== null) tries.push(n >= 10000n ? withCommas(n) : n.toString());
  for (let i = 1; i < words.length; i++) {
    // two halves, as years are said: "nineteen | eighty four", "twenty | oh five"
    const a = count(words.slice(0, i));
    const rest = words.slice(i);
    const b = rest[0] === "oh" && rest.length === 2 ? count(rest.slice(1)) : count(rest);
    if (a !== null && b !== null && a >= 1n && a <= 99n && b >= 0n && b <= 99n) tries.push(`${a}${b.toString().padStart(2, "0")}`);
  }
  if (words.length > 1 && words.every((w) => w === "oh" || (VALUE.get(w) ?? 10n) < 10n)) {
    tries.push(words.map((w) => (w === "oh" ? "0" : VALUE.get(w).toString())).join(""));
  }
  for (const s of tries) if (integerReadings(s).includes(text)) return s;
  return null;
}

const NUMBER_WORDS = new Set([...VALUE.keys(), ...SCALE.keys(), "hundred", "and", "oh"]);
const LARGE = new Set([...SCALE.keys(), "hundred"]);

/**
 * The model sometimes marks only a part of a number: "one hundred and [fifty]". Looks at the number words
 * around words[i..j), no further than words[low..high), and returns [start, end, digits] of the longest run
 * that holds words[i..j), is one whole number and has "hundred" or a larger unit in it; null if there is no
 * such run longer than words[i..j).
 */
export function widen(words, i, j, low, high) {
  let a = i;
  let b = j;
  while (a > low && NUMBER_WORDS.has(words[a - 1])) a--;
  while (b < high && NUMBER_WORDS.has(words[b])) b++;
  let best = null;
  for (let s = a; s <= i; s++) {
    for (let e = b; e >= j; e--) {
      const run = words.slice(s, e);
      if (e - s <= (best ? best[1] - best[0] : j - i) || !run.some((w) => LARGE.has(w))) continue;
      const digits = spokenToDigits(run);
      if (digits !== null) best = [s, e, digits];
    }
  }
  return best;
}
