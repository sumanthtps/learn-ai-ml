"""Board for docs/BITS/llm-for-gen-ai/session-2/02-pre-training-objectives.md.

Run from the repo root:

    python3 scripts/infographics/bits_llm_obj.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from board import Board

OUT = Path(__file__).resolve().parents[2] / "static" / "img" / "bits-llm"


def loss_board():
    b = Board(1200, 700, "From free labels to loss and perplexity", "Left: the text supplies its own answers. Right: the loss of three positions, then perplexity")
    b.group(20, 95, 560, 580, "Labels cut out of the text", "blue")
    t = b.card(45, 140, 510, 80, "Raw text, 14 tokens", ["The model learns language from text . The model ..."], "grey", size=12)
    x = b.card(45, 265, 510, 80, "X: the tokens without the last", ["The  model  learns  language  from  text  .  The  model  learns ..."], "blue", size=12)
    y = b.card(45, 390, 510, 80, "Y: the tokens shifted left by one", ["model  learns  language  from  text  .  The  model  learns ..."], "green", size=12)
    n = b.card(45, 515, 510, 130, "Counting", ["14 training tokens give 13 (X, Y) pairs", "vocabulary: 9 entries, not 14", "teacher forcing: every position sees the true X"], "yellow", size=12)
    b.arrow(t.bottom(), x.top())
    b.arrow(x.bottom(), y.top(), label="shift")
    b.arrow(y.bottom(), n.top())

    b.group(620, 95, 560, 580, "Loss and perplexity by hand", "green")
    s1 = b.card(645, 140, 510, 80, "1. Probability of the true token", ["0.5      0.25      0.125"], "green", size=13)
    s2 = b.card(645, 255, 510, 80, "2. Loss per position: -ln p", ["0.6931   1.3863   2.0794"], "green", size=13)
    s3 = b.card(645, 370, 510, 80, "3. Average: L", ["(0.6931 + 1.3863 + 2.0794) / 3 = 1.3863"], "green", size=12)
    s4 = b.card(645, 485, 510, 80, "4. Perplexity = exp(L)", ["exp(1.3863) = 4.0"], "teal", size=13)
    for a, c in ((s1, s2), (s2, s3), (s3, s4)):
        b.arrow(a.bottom(), c.top())
    b.card(645, 590, 510, 70, "Check", ["a uniform guess over 8 words has loss 2.0794, perplexity 8"], "yellow", size=12)
    return b


def main():
    path = loss_board().save(OUT / "objectives-loss-worked-example.svg")
    print(path.relative_to(OUT.parents[2]))


if __name__ == "__main__":
    main()
