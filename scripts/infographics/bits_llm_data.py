"""Infographic for docs/BITS/llm-for-gen-ai/session-2/03-pre-training-data.md.

Run from the repo root:

    python3 scripts/infographics/bits_llm_data.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from board import Board, PALETTE, MONO, INK, FAINT, esc

OUT = Path(__file__).resolve().parents[2] / "static" / "img" / "bits-llm"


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


def line(b, pts, stroke, width=3):
    d = " ".join(("M" if i == 0 else "L") + f"{x:.1f},{y:.1f}" for i, (x, y) in enumerate(pts))
    b.parts.append(f'<path d="{d}" fill="none" stroke="{stroke}" stroke-width="{width}"/>')


def annealing():
    b = Board(1200, 700, "Annealing: the last stage of pre-training", "Schematic: the learning rate falls to zero while the data mix shifts to scarce, high-quality data")
    b.group(20, 95, 1160, 330, "Three stages of the Llama 3 recipe", "blue")
    cols = [
        (45, "Stage 1: initial pre-training", ["huge general mix", "web, books, code, maths", "learning rate: warm up,", "then decay"], "grey"),
        (425, "Stage 2: long context", ["same objective", "context grows in steps", "8K up to 128K tokens"], "orange"),
        (805, "Stage 3: annealing", ["small, high-quality mix", "maths and code upsampled", "learning rate linearly to 0"], "green"),
    ]
    boxes = []
    for x, t, lines, c in cols:
        boxes.append(b.card(x, 140, 350, 125, t, lines, c, size=12))
    b.arrow(boxes[0].right(), boxes[1].left())
    b.arrow(boxes[1].right(), boxes[2].left())

    x0, x1, yt, yb = 75, 1125, 320, 405
    raw_text(b, 60, 300, "learning rate", 12, INK, "start", "700")
    rect(b, x0, yt, x1 - x0, yb - yt, "#ffffff", "#ced4da", 1, 2)
    pts = [(x0, yb - 8), (x0 + 60, yt + 12), (x0 + 300, yt + 28), (x0 + 700, yt + 45), (x0 + 760, yt + 48), (x1 - 8, yb - 4)]
    line(b, pts, PALETTE["green"]["stroke"])
    raw_text(b, x0 + 700 + 10, yt + 25, "warm-up, slow decay, then a straight line to 0", 11, FAINT, "end")
    raw_text(b, x1 - 12, yb - 14, "0", 12, PALETTE["green"]["text"], "end", "700")

    b.group(20, 445, 1160, 235, "What changes in the data, and what it bought", "yellow")
    raw_text(b, 45, 495, "mix, early", 12, INK, "start", "700")
    raw_text(b, 45, 545, "mix, last stage", 12, INK, "start", "700")
    cols_mix = ["blue", "purple", "orange", "teal"]
    early = [0.55, 0.25, 0.12, 0.08]
    late = [0.20, 0.15, 0.35, 0.30]
    for row, shares in ((480, early), (530, late)):
        x = 190
        for share, name in zip(shares, cols_mix):
            w = 420 * share
            c = PALETTE[name]
            rect(b, x, row, w, 30, c["fill"], c["stroke"])
            x += w
    raw_text(b, 190, 585, "blue: general   purple: other", 11, FAINT, "start")
    raw_text(b, 190, 603, "orange: maths   teal: code", 11, FAINT, "start")
    raw_text(b, 190, 621, "bar lengths are schematic, not measured", 11, FAINT, "start")
    b.card(670, 485, 490, 175, "Result reported for Llama 3", ["8B model: GSM8K +24.0%, MATH +6.4%", "405B model: negligible gain", "low learning rate: small updates,", "so the small set is not memorised"], "green", size=12)
    return b


if __name__ == "__main__":
    print(annealing().save(OUT / "pre-training-data-annealing.svg"))
