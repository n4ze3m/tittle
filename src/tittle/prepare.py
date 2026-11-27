"""Makes the training text.

Reads the manual English captions of YODAS (CC BY 3.0), keeps the videos whose captions are properly punctuated
and capitalised, and writes them as the words the recognizer would output plus one label per word:
label = 16 * number + 4 * mark + case, mark: 0 none, 1 comma, 2 full stop, 3 question mark; case: 0 lower,
1 Capital, 2 UPPER, 3 mixed (iPhone); number: 0 a plain word, 1 the first word of a number the caption wrote in
digits, 2 a later word of it. Writes data/text/ and data/spelling_counts.json. About 15 GB of captions are
downloaded to data/raw/.

    python -m tittle.prepare
"""
import collections
import hashlib
import json
import os
import re
import urllib.request
import zlib
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

from tittle.numbers import integer_readings

RAW, OUT = "data/raw", "data/text"
PARTS = ["en000", "en001", "en002", "en003", "en004", "en005"]
SPEAKER = re.compile(r"^(?:>>+\s*)?(?:(?:[A-Z][A-Za-z.'\-]*(?: [A-Z][A-Za-z.'\-]*){0,3}|[A-Z ]{2,25}):\s+)?")
NOISE = re.compile(r"\[[^\]]*\]|\([^)]*\)|<[^>]*>|♪[^♪]*♪|[♪♫]")
DASH = re.compile(r"\s*[—–]\s*|\s+-+\s+|--+")
TOKEN = re.compile(r"^[\"'(\[{*_~]*(.*?)([\"')\]}*_~.,!?;:…]*)$")
WORD = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)*")
NUMBER = re.compile(r"\d{1,3}(?:,\d{3}){1,2}|\d{1,9}")
INITIALS = re.compile(r"(?:[A-Za-z]\.)+[A-Za-z]?")
COMMON = {"the", "and", "to", "of", "a", "in", "is", "that", "it", "you", "i", "for", "this"}
FIRST_PERSON = {"i", "i'm", "i'll", "i've", "i'd"}


def get(url, tries=6):
    for _ in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=120) as r:
                return r.read()
        except Exception as e:
            err = e
    raise err


def fetch(path):
    dst = f"{RAW}/{path.replace('/', '_')}"
    if not os.path.exists(dst):
        data = get(f"https://huggingface.co/datasets/espnet/yodas/resolve/main/{path}")
        open(dst + ".tmp", "wb").write(data)
        os.replace(dst + ".tmp", dst)
    return dst


def case_of(w):
    low = w.lower()
    if w == low:
        return 0
    if w[0].isupper() and w[1:] == low[1:]:
        return 1
    return 2 if w.isupper() else 3


def read_line(text, out, mixed):
    """Appends [word, mark, case, number] items for one caption line."""
    text = text.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"').replace("&", " and ")
    text = DASH.sub(", ", NOISE.sub(" ", SPEAKER.sub("", text)))
    for tok in text.split():
        core, tail = TOKEN.match(tok).groups()
        mark = 3 if "?" in tail else 2 if any(c in tail for c in ".!…") else 1 if any(c in tail for c in ",;:") else 0
        items = []
        if INITIALS.fullmatch(core) and len(core) > 2:
            items = [[c.lower(), 0, 1, 0] for c in core if c != "."]
            mark = 0 if mark == 2 else mark  # the dot belongs to the abbreviation
        elif core:
            for part in re.split(r"[-/]", core):
                part = part.strip("'")
                if WORD.fullmatch(part):
                    c = case_of(part)
                    if c == 3:
                        mixed[part.lower()][part] += 1
                    items.append([part.lower(), 0, c, 0])
                elif NUMBER.fullmatch(part):
                    # People say a number in more than one way; take the usual reading two times in three.
                    said = integer_readings(part)
                    pick = zlib.crc32(f"{part} {len(out)} {len(items)}".encode())
                    said = said[0 if pick % 3 else (pick // 3) % len(said)].split()
                    items += [[w, 0, 0, 1 if k == 0 else 2] for k, w in enumerate(said)]
                else:
                    items = None
                    break
        if items is None:
            continue  # a token that cannot be turned into spoken words (prices, web addresses, other alphabets)
        if items:
            items[-1][1] = mark
            out += items
        elif mark and out:
            out[-1][1] = max(out[-1][1], mark)


def good(items):
    n = len(items)
    if n < 100:
        return "short"
    ends = sum(1 for x in items if x[1] >= 2)
    if not ends or not 4 <= n / ends <= 40:
        return "sentence length"
    if sum(1 for x in items if x[1] == 1) < n / 50:
        return "few commas"
    upper = sum(1 for x in items if x[2] == 2) / n
    cap = sum(1 for x in items if x[2] == 1) / n
    if upper > 0.08 or not 0.04 <= cap <= 0.35:
        return "case"
    starts = [b[2] >= 1 for a, b in zip(items, items[1:]) if a[1] >= 2]
    if starts and sum(starts) / len(starts) < 0.85:
        return "sentence starts"
    me = [x[2] >= 1 for x in items if x[0] in FIRST_PERSON]
    if len(me) >= 3 and sum(me) / len(me) < 0.9:
        return "lower-case i"
    if sum(1 for x in items if x[0] in COMMON) / n < 0.15:
        return "not english"
    return None


def process(src):
    dst = f"{OUT}/{os.path.basename(src)}"
    if os.path.exists(dst + ".json"):
        return json.load(open(dst + ".json"))
    stats, mixed = collections.Counter(), collections.defaultdict(collections.Counter)
    with open(dst + ".tmp", "w") as out:
        def emit(video, items):
            if not items:
                return
            why = good(items)
            stats[why or "kept"] += 1
            if why is None:
                stats["words"] += len(items)
                split = int(hashlib.md5(video.encode()).hexdigest(), 16) % 200
                name = "dev" if split == 0 else "test" if split == 1 else "train"
                out.write(f"{name}\t{video}\t" + " ".join(f"{w}:{d * 16 + m * 4 + c:x}" for w, m, c, d in items) + "\n")
        video, items = None, []
        for line in open(src, errors="replace"):
            key, _, text = line.rstrip("\n").partition(" ")
            if key[:11] != video:
                emit(video, items)
                video, items = key[:11], []
            read_line(text, items, mixed)
        emit(video, items)
    os.replace(dst + ".tmp", dst)
    result = {"stats": dict(stats), "mixed": {k: dict(v) for k, v in mixed.items()}}
    json.dump(result, open(dst + ".json", "w"))
    return result


def main():
    os.makedirs(RAW, exist_ok=True)
    os.makedirs(OUT, exist_ok=True)
    files = []
    for part in PARTS:
        listing = json.loads(get(f"https://huggingface.co/api/datasets/espnet/yodas/tree/main/data/{part}/text?limit=1000"))
        files += [x["path"] for x in listing]
    print("files", len(files), flush=True)
    with ThreadPoolExecutor(16) as ex:
        local = list(ex.map(fetch, files))
    print("downloaded", flush=True)
    total, mixed = collections.Counter(), collections.defaultdict(collections.Counter)
    with ProcessPoolExecutor(8) as ex:
        for i, r in enumerate(ex.map(process, sorted(local), chunksize=8), 1):
            total.update(r["stats"])
            for word, forms in r["mixed"].items():
                mixed[word].update(forms)
            if i % 300 == 0:
                print(i, dict(total), flush=True)
    json.dump({k: dict(v) for k, v in mixed.items()}, open("data/spelling_counts.json", "w"))
    print("BUILDDONE", json.dumps(dict(total)), flush=True)


if __name__ == "__main__":
    main()
