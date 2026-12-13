import re
import sys
from pathlib import Path

STOP = set(
    "the and for are you can not but all out one has how now with from that this then there which what have will were about where "
    "when would could should some just also here your into than them their other more very much only each many same over need its "
    "had who why get was our any may too able right okay like maybe know said yeah thing things those these because being going "
    "got let see say one two".split()
)


def tokens(text):
    return [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOP and len(w) > 2]


def read_rows(path):
    rows = []
    for line in Path(path).read_text().splitlines():
        m = re.match(r"(\d+): (.*)", line)
        if m:
            rows.append((int(m.group(1)), m.group(2)))
    return rows


def main():
    if len(sys.argv) < 3:
        print("usage: coverage_check.py transcript.txt notes1.md [notes2.md ...] [--min-words 10] [--threshold 0.35] [--show 120]")
        sys.exit(2)
    args = sys.argv[1:]
    opts = {"--min-words": 10, "--threshold": 0.35, "--show": 120}
    files = []
    i = 0
    while i < len(args):
        if args[i] in opts:
            opts[args[i]] = type(opts[args[i]])(args[i + 1])
            i += 2
        else:
            files.append(args[i])
            i += 1
    transcript, notes = files[0], files[1:]
    note_tokens = []
    for n in notes:
        note_tokens += tokens(Path(n).read_text())
    bigrams = set(zip(note_tokens, note_tokens[1:]))
    words = set(note_tokens)
    rows = read_rows(transcript)
    judged, low = 0, []
    for num, text in rows:
        t = tokens(text)
        if len(t) < opts["--min-words"]:
            continue
        judged += 1
        grams = list(zip(t, t[1:]))
        ratio = sum(g in bigrams for g in grams) / len(grams)
        missing = sorted({w for w in t if w not in words})
        if ratio < opts["--threshold"]:
            low.append((num, ratio, missing, text))
    print("rows judged: %d, below threshold: %d (%.0f%% covered)" % (judged, len(low), 100 * (1 - len(low) / max(judged, 1))))
    for num, ratio, missing, text in low:
        print("%d  %.2f  words not in notes: %s" % (num, ratio, " ".join(missing)[:80]))
        print("      " + text[: opts["--show"]])


main()
