import re
import sys
from pathlib import Path

STOP = set(
    "the and for are you can not but all out one has how now with from that this then there which what have will were about where "
    "when would could should some just also here your into than them their other more very much only each many same over need its".split()
)


def tokens(text):
    return [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOP]


def main():
    if len(sys.argv) < 3:
        print("usage: deck_audit.py deck.txt notes1.md [notes2.md ...] [--slides 4-30] [--threshold 0.4]")
        sys.exit(2)
    args = sys.argv[1:]
    lo, hi, thr = 1, 10**6, 0.4
    files = []
    i = 0
    while i < len(args):
        if args[i] == "--slides":
            a, b = args[i + 1].split("-")
            lo, hi = int(a), int(b)
            i += 2
        elif args[i] == "--threshold":
            thr = float(args[i + 1])
            i += 2
        else:
            files.append(args[i])
            i += 1
    deck, notes = files[0], files[1:]
    note_tokens = []
    for n in notes:
        note_tokens += tokens(Path(n).read_text())
    bigrams = set(zip(note_tokens, note_tokens[1:]))
    words = set(note_tokens)
    slide = 0
    flagged = 0
    for line in Path(deck).read_text().splitlines():
        m = re.match(r"=== (?:SLIDE|PAGE) (\d+)", line)
        if m:
            slide = int(m.group(1))
            continue
        if not lo <= slide <= hi:
            continue
        line = line.strip()
        if re.match(r"^\[\d+\]", line) or "http" in line:
            continue
        t = tokens(line)
        if len(t) < 4:
            continue
        grams = list(zip(t, t[1:]))
        ratio = sum(g in bigrams for g in grams) / len(grams)
        missing = [w for w in t if w not in words]
        if ratio < thr and (len(missing) >= 2 or ratio < 0.2):
            flagged += 1
            print("slide %d  %.2f  %s" % (slide, ratio, line[:160]))
    print("flagged lines: %d" % flagged)


main()
