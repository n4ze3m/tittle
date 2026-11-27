"""Whole numbers between digits and spoken words.

    integer_readings("2026")                        ->  ["twenty twenty six", "two thousand twenty six", ...]
    spoken_to_digits(["twenty", "twenty", "six"])   ->  "2026"
    spoken_to_digits(["ten", "dollars"])            ->  None

People say a number in more than one way, so integer_readings gives every usual reading, most likely first.
spoken_to_digits goes the other way and is strict: a run of words becomes digits only if the digits, read
back, give the same words again. widen repairs a number of which the model marked only a part.
"""

ONES = ("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen "
        "sixteen seventeen eighteen nineteen").split()
TENS = "zero ten twenty thirty forty fifty sixty seventy eighty ninety".split()
SCALES = [(10**12, "trillion"), (10**9, "billion"), (10**6, "million"), (1000, "thousand")]


def below_hundred(n):
    return ONES[n] if n < 20 else TENS[n // 10] + ("" if n % 10 == 0 else " " + ONES[n % 10])


def below_thousand(n, with_and):
    hundreds, rest = divmod(n, 100)
    parts = [ONES[hundreds] + " hundred"] if hundreds else []
    if rest:
        parts.append(("and " if hundreds and with_and else "") + below_hundred(rest))
    return " ".join(parts)


def cardinal(n, with_and=False):
    if n == 0:
        return "zero"
    parts = []
    for value, name in SCALES:
        count, n = divmod(n, value)
        if count:
            parts.append(below_thousand(count, with_and) + " " + name)
    if n:
        parts.append(("and " if parts and n < 100 and with_and else "") + below_thousand(n, with_and))
    return " ".join(parts)


def spell_digits(s):
    return " ".join(ONES[int(c)] for c in s)


def unique(items):
    seen, out = set(), []
    for item in items:
        if item and item not in seen:
            seen.add(item)
            out.append(item)
    return out


def year_readings(n):
    century, rest = divmod(n, 100)
    if rest == 0:
        return [cardinal(n)] if century % 10 == 0 else [below_hundred(century) + " hundred"]
    if rest < 10:
        if century == 20:
            return [f"two thousand {ONES[rest]}", f"two thousand and {ONES[rest]}", f"twenty oh {ONES[rest]}"]
        return [f"{below_hundred(century)} oh {ONES[rest]}"]
    out = [f"{below_hundred(century)} {below_hundred(rest)}"]
    if century == 20:
        out += [f"two thousand {below_hundred(rest)}", f"two thousand and {below_hundred(rest)}"]
    return out


def integer_readings(s):
    """Every way the digits may be said, most likely first. s: digits, possibly with thousands commas."""
    plain = s.replace(",", "")
    if len(plain) > 15:
        return [spell_digits(plain)]
    n = int(plain)
    out = []
    if "," not in s and len(plain) == 4 and 1100 <= n <= 2099:
        out += year_readings(n)
    out += [cardinal(n), cardinal(n, with_and=True)]
    if "," not in s and len(plain) in (3, 4) and plain[0] != "0" and n % 100 >= 10:
        out.append(f"{below_hundred(n // 100)} {below_hundred(n % 100)}")
    if plain[0] == "0" and len(plain) > 1 or ("," not in s and len(plain) >= 7):
        out.insert(0, spell_digits(plain)) if plain[0] == "0" else out.append(spell_digits(plain))
    return unique(out)


_VALUE = {w: i for i, w in enumerate(ONES)} | {w: 10 * i for i, w in enumerate(TENS) if i >= 2}
_SCALE = {name: value for value, name in SCALES}


def _count(words):
    """The value of a plain count such as "three hundred and five thousand", or None."""
    total = cur = 0
    for w in words:
        if w == "and":
            continue
        if w in _VALUE:
            cur += _VALUE[w]
        elif w == "hundred":
            cur = (cur or 1) * 100
        elif w in _SCALE:
            total, cur = total + (cur or 1) * _SCALE[w], 0
        else:
            return None
    return total + cur


def spoken_to_digits(words):
    """The digits of one spoken whole number, or None when the words are not a number that integer_readings
    would have read out that way. Counts from 10,000 up get commas."""
    text = " ".join(words)
    tries = []
    n = _count(words)
    if n is not None:
        tries.append(f"{n:,}" if n >= 10000 else str(n))
    for i in range(1, len(words)):  # two halves, as years are said: "nineteen | eighty four", "twenty | oh five"
        a, rest = _count(words[:i]), words[i:]
        b = _count(rest[1:]) if rest[0] == "oh" and len(rest) == 2 else _count(rest)
        if a is not None and b is not None and 1 <= a <= 99 and 0 <= b <= 99:
            tries.append(f"{a}{b:02d}")
    if len(words) > 1 and all(w == "oh" or _VALUE.get(w, 10) < 10 for w in words):
        tries.append("".join("0" if w == "oh" else str(_VALUE[w]) for w in words))
    for s in tries:
        if text in integer_readings(s):
            return s
    return None


NUMBER_WORDS = set(_VALUE) | set(_SCALE) | {"hundred", "and", "oh"}
LARGE = set(_SCALE) | {"hundred"}


def widen(words, i, j, low, high):
    """The model sometimes marks only a part of a number: "one hundred and [fifty]". Looks at the number words
    around words[i:j], no further than words[low:high], and returns (start, end, digits) of the longest run
    that holds words[i:j], is one whole number and has "hundred" or a larger unit in it; None if there is no
    such run longer than words[i:j]."""
    a, b = i, j
    while a > low and words[a - 1] in NUMBER_WORDS:
        a -= 1
    while b < high and words[b] in NUMBER_WORDS:
        b += 1
    best = None
    for s in range(a, i + 1):
        for e in range(b, j - 1, -1):
            if e - s <= (best[1] - best[0] if best else j - i) or not LARGE.intersection(words[s:e]):
                continue
            digits = spoken_to_digits(words[s:e])
            if digits is not None:
                best = (s, e, digits)
    return best
