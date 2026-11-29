"""Infographics for docs/BITS/llm-for-gen-ai/session-2 pre-training and scaling-laws.

Run from the repo root:

    python3 scripts/infographics/bits_llm_c.py
    python3 scripts/infographics/bits_llm_c.py pre-training-data-pipeline
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from board import Board, PALETTE, MONO, INK, FAINT, esc

OUT = Path(__file__).resolve().parents[2] / "static" / "img" / "bits-llm"
BOARDS = {}
NAMES = {}


def board(name):
    def deco(fn):
        BOARDS[fn.__name__] = fn
        NAMES[fn.__name__] = name
        return fn
    return deco


def rect(b, x, y, w, h, fill, stroke, width=1.4, rx=3):
    b.parts.append(
        f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{rx}" fill="{fill}" '
        f'stroke="{stroke}" stroke-width="{width}"/>'
    )


def raw_text(b, x, y, text, size=12, fill=INK, anchor="middle", weight="400"):
    b.parts.append(
        f'<text xml:space="preserve" x="{x:.1f}" y="{y:.1f}" text-anchor="{anchor}" font-family="{MONO}" '
        f'font-size="{size}" font-weight="{weight}" fill="{fill}">{esc(text)}</text>'
    )


@board("pre-training-data-pipeline")
def pre_training_pipeline():
    b = Board(1200, 660, "From raw text to a base model", "Every stage before pre-training works on the data; the objective never changes")
    b.group(20, 95, 1160, 300, "The data pipeline", "blue")
    raw = b.cylinder(40, 150, 170, 150, "Raw corpus", ["web crawl", "books, code", "papers"], "grey")
    stages = [
        ("1. Filter", ["quality, spam,", "language", "'#$^&' removed"], "orange"),
        ("2. De-duplicate", ["n-gram / MinHash", "copies 0.930: flagged", "paraphrase 0.062: missed"], "red"),
        ("3. Remove PII", ["Alice -> [Somebody]", "abc@x.com -> [EMAIL]"], "purple"),
        ("4. Tokenize + pack", ["byte-level BPE", "doc <eos> doc <eos>", "fills each window"], "teal"),
    ]
    xs = [245, 475, 705, 935]
    prev = raw
    boxes = []
    for x, (title, lines, color) in zip(xs, stages):
        c = b.card(x, 145, 200, 160, title, lines, color, size=12)
        b.arrow(prev.right(), c.left())
        prev = c
        boxes.append(c)
    b.text(600, 360, "Each stage removes something before the model sees it: garbage in, garbage out", 13, "blue", italic=True)

    mix = b.card(40, 440, 300, 120, "Mixture and curriculum", ["what share of each source,", "in which stage", "e.g. more code late"], "yellow", size=12)
    pre = b.card(450, 440, 300, 120, "Pre-training", ["next-token prediction", "teacher forcing, causal mask", "loss = cross-entropy"], "green", size=12)
    base = b.card(860, 440, 300, 120, "Base model", ["general knowledge", "not yet useful for a task"], "grey", size=12)
    b.arrow(boxes[-1].bottom(), mix.top(), via=[(1035, 410), (190, 410)], label="token stream")
    b.arrow(mix.right(), pre.left(), label="batches")
    b.arrow(pre.right(), base.left())
    post = b.card(860, 595, 300, 46, "Post-training: SFT, RLHF, DPO", [], "pink", size=12)
    b.arrow(base.bottom(), post.top())
    b.text(450, 615, "Llama 3: about 15T training tokens", 13, "green", anchor="start")
    return b


@board("pre-training-worked-example")
def pre_training_worked():
    b = Board(1200, 760, "Two calculations: the loss, and the padding packing removes", "Left: three positions of the true next token. Right: a 1,000-token window and documents of 100, 250 and 750 tokens")
    b.group(20, 95, 480, 640, "Loss and perplexity", "green")
    s1 = b.card(45, 140, 430, 80, "1. Probability of the true token", ["0.5      0.25      0.125"], "green", size=13)
    s2 = b.card(45, 255, 430, 80, "2. Loss per position: -ln p", ["0.6931   1.3863   2.0794"], "green", size=13)
    s3 = b.card(45, 370, 430, 80, "3. Average: L", ["(0.6931 + 1.3863 + 2.0794) / 3 = 1.3863"], "green", size=12)
    s4 = b.card(45, 485, 430, 80, "4. Perplexity = exp(L)", ["exp(1.3863) = 4.0"], "teal", size=13)
    for a, c in ((s1, s2), (s2, s3), (s3, s4)):
        b.arrow(a.bottom(), c.top())
    b.card(45, 600, 430, 110, "Check", ["inverse probabilities 2, 4 and 8", "cube root of 64 = 4", "as unsure as a uniform pick of 4"], "yellow", size=12)

    b.group(530, 95, 650, 640, "Packing", "teal")
    x0, bw = 640, 500
    scale = bw / 1000
    doc_cols = ["blue", "orange", "purple"]
    raw_text(b, 555, 152, "One document per window", 14, PALETTE["red"]["text"], "start", "700")
    rows = [(100, 900), (250, 750), (750, 250)]
    for i, (d, p) in enumerate(rows):
        y = 170 + i * 46
        raw_text(b, 630, y + 21, f"row {i + 1}", 12, INK, "end")
        c = PALETTE[doc_cols[i]]
        rect(b, x0, y, d * scale, 30, c["fill"], c["stroke"])
        rect(b, x0 + d * scale, y, p * scale, 30, "#f1f3f5", "#adb5bd")
        raw_text(b, x0 + d * scale / 2, y + 20, f"{d}", 12, c["text"], "middle", "700")
        raw_text(b, x0 + d * scale + p * scale / 2, y + 20, f"pad {p}", 12, FAINT)
    raw_text(b, 555, 335, "3 windows, 3,000 slots: padding 900 + 750 + 250 = 1,900 (63%)", 12, INK, "start", "700")

    raw_text(b, 555, 395, "Packed: doc1 <eos> doc2 <eos> doc3 <eos>", 14, PALETTE["green"]["text"], "start", "700")
    raw_text(b, 555, 420, "101 + 251 + 751 = 1,103 tokens", 12, INK, "start")
    eos = "#212529"
    y = 445
    raw_text(b, 630, y + 21, "row 1", 12, INK, "end")
    segs = [(0, 100, 0), (101, 250, 1), (352, 648, 2)]
    for start, length, k in segs:
        c = PALETTE[doc_cols[k]]
        rect(b, x0 + start * scale, y, length * scale, 30, c["fill"], c["stroke"])
    for e in (100, 351):
        rect(b, x0 + e * scale, y, max(scale, 2), 30, eos, eos, 0.5, 0)
    raw_text(b, x0 + 50 * scale, y + 20, "100", 12, PALETTE["blue"]["text"], "middle", "700")
    raw_text(b, x0 + 226 * scale, y + 20, "250", 12, PALETTE["orange"]["text"], "middle", "700")
    raw_text(b, x0 + 676 * scale, y + 20, "first 648 of doc3", 12, PALETTE["purple"]["text"], "middle", "700")
    y2 = 491
    raw_text(b, 630, y2 + 21, "row 2", 12, INK, "end")
    c = PALETTE["purple"]
    rect(b, x0, y2, 102 * scale, 30, c["fill"], c["stroke"])
    rect(b, x0 + 102 * scale, y2, max(scale, 2), 30, eos, eos, 0.5, 0)
    rect(b, x0 + 103 * scale, y2, 897 * scale, 30, "#f1f3f5", "#adb5bd")
    raw_text(b, x0 + 51 * scale, y2 + 20, "102", 12, c["text"], "middle", "700")
    raw_text(b, x0 + 103 * scale + 897 * scale / 2, y2 + 20, "pad 897", 12, FAINT)
    raw_text(b, 555, 556, "2 windows, 2,000 slots: 2,000 - 1,103 = 897 padding (44.9%)", 12, INK, "start", "700")
    raw_text(b, 555, 578, "EOS tokens at positions 100 and 351 of row 1", 12, INK, "start")

    b.card(555, 605, 600, 105, "Why it matters at scale", ["padding is left only at the end of the stream", "2,000 documents: 56.9% wasted unpacked, 0.0% packed", "cost: doc3 is split across two windows"], "yellow", size=12)
    return b


@board("scaling-laws-big-picture")
def scaling_big_picture():
    b = Board(1200, 640, "Plan the one expensive run with cheap small ones", "Compute buys either a bigger model or more tokens: C = 6 x N x D")
    b.group(20, 95, 1160, 220, "Cheap: small-scale experiments", "green")
    c0 = b.card(40, 150, 240, 120, "Fixed budget C", ["C = 6 x N x D", "6 FLOPs per parameter", "per training token"], "yellow", size=12)
    c1 = b.card(320, 150, 240, 120, "Train small models", ["several N and D", "measure the loss"], "green", size=12)
    c2 = b.card(600, 150, 240, 120, "Fit loss curves", ["L falls as a power law", "L = (N_c / N)^0.076", "x0.839 per 10x N"], "green", size=12)
    c3 = b.card(880, 150, 280, 120, "Extrapolate", ["to the big budget", "an estimate,", "not a promise"], "green", size=12)
    for a, c in ((c0, c1), (c1, c2), (c2, c3)):
        b.arrow(a.right(), c.left())
    lock = b.card(880, 360, 280, 90, "Lock the recipe", ["N, D, data mix"], "blue", size=12)
    run = b.card(880, 500, 280, 90, "One big run", ["costs millions, runs once"], "red", size=12)
    b.arrow(c3.bottom(), lock.top())
    b.arrow(lock.bottom(), run.top())

    b.group(20, 345, 820, 270, "Two rules for 10x more compute", "purple")
    b.table(45, 395, [190, 200, 200, 190], [
        ["rule", "model", "data", "tokens/param"],
        ["Kaplan 2020", "x5.37 (C^0.73)", "x1.86 (C^0.27)", "falls"],
        ["Chinchilla 2022", "x3.16 (C^0.5)", "x3.16 (C^0.5)", "stays 20"],
    ], "purple", size=13, row_h=44)
    b.text(430, 560, "Chinchilla 70B on 1.4T beat Gopher 280B on 0.3T at similar compute", 13, "purple")
    b.text(430, 588, "Today: Llama 3 8B on 15T, about 1,900 tokens per parameter", 13, "red")
    return b


@board("scaling-laws-worked-example")
def scaling_worked():
    b = Board(1200, 560, "Four steps from a budget to a model size", "The numbers of the worked example; the allocator code prints the same values")
    s1 = b.card(30, 110, 490, 170, "1. Compute of a known run", ["Chinchilla: N = 70B, D = 1.4T", "", "C = 6 x 70e9 x 1.4e12", "  = 5.88e23 FLOPs"], "yellow", size=13, align="left")
    s2 = b.card(680, 110, 490, 170, "2. Split a new budget, D = 20N", ["C = 1.2e21 FLOPs", "C = 6 x N x 20N = 120 N^2", "N = sqrt(1.2e21 / 120) = 3.16e9", "  about 3.2B parameters", "D = 20 x 3.16e9 = 63.2e9 tokens"], "green", size=13, align="left")
    s3 = b.card(30, 350, 490, 170, "3. Ten times the budget", ["fixed ratio: C = 6 r N^2", "N grows as sqrt(C)", "model x3.16, data x3.16", "3.16 x 3.16 = 10"], "blue", size=13, align="left")
    s4 = b.card(680, 350, 490, 170, "4. What 10x the model buys", ["Kaplan: L = (N_c / N)^0.076", "N x 10  ->  L x 10^-0.076 = 0.839", "about 16% lower loss", "1B: 2.376   10B: 1.994"], "purple", size=13, align="left")
    b.arrow(s1.right(), s2.left(), label="invert 6ND")
    b.arrow(s2.bottom(), s3.top(), via=[(925, 315), (275, 315)], label="scale C by 10")
    b.arrow(s3.right(), s4.left(), label="loss")
    return b


def main(names):
    todo = names or list(BOARDS)
    for name in todo:
        key = next(k for k, v in NAMES.items() if k == name or v == name or v.endswith(name))
        path = BOARDS[key]().save(OUT / f"{NAMES[key]}.svg")
        print(path.relative_to(OUT.parents[2]))


if __name__ == "__main__":
    main(sys.argv[1:])
