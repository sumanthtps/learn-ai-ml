"""Infographics for docs/BITS/llm-for-gen-ai: NLP primer, intro to LLMs, landscape.

Run from the repo root:

    python3 scripts/infographics/bits_llm_a.py
    python3 scripts/infographics/bits_llm_a.py nlp-primer-text-to-numbers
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


def raw_text(b, x, y, text, size=12, fill=INK, anchor="middle", weight="400"):
    b.parts.append(
        f'<text xml:space="preserve" x="{x:.1f}" y="{y:.1f}" text-anchor="{anchor}" font-family="{MONO}" '
        f'font-size="{size}" font-weight="{weight}" fill="{fill}">{esc(text)}</text>'
    )


def rect(b, x, y, w, h, fill, stroke, width=1.6, rx=4):
    b.parts.append(
        f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{rx}" fill="{fill}" '
        f'stroke="{stroke}" stroke-width="{width}"/>'
    )


def grid(b, x, y, rows, cols, mask, color, cell=40, label_w=60):
    c = PALETTE[color]
    for j, name in enumerate(cols):
        raw_text(b, x + label_w + j * cell + cell / 2, y - 8, name, 12, INK)
    for i, name in enumerate(rows):
        raw_text(b, x + label_w - 8, y + i * cell + cell / 2 + 4, name, 12, INK, anchor="end")
        for j in range(len(cols)):
            on = mask[i][j]
            rect(b, x + label_w + j * cell, y + i * cell, cell, cell,
                 c["stroke"] if on else "#ffffff", c["stroke"] if on else "#ced4da", 1.2, 2)
            raw_text(b, x + label_w + j * cell + cell / 2, y + i * cell + cell / 2 + 5,
                     "1" if on else "0", 13, "#ffffff" if on else FAINT, weight="700")
    return x + label_w + len(cols) * cell, y + len(rows) * cell


@board("nlp-primer-text-to-numbers")
def nlp_big_picture():
    b = Board(1100, 640, "From a pile of text to tasks", "Each stage's output is the next stage's input")
    b.group(20, 95, 1060, 225, "Part 1: text to numbers", "blue")
    w, gap, y = 205, 68, 140
    xs = [40 + i * (w + gap) for i in range(4)]
    c1 = b.card(xs[0], y, w, 150, "Corpus", ["web, books, code,", "papers, chats", "Llama 3: about", "15 trillion tokens"], "blue")
    c2 = b.card(xs[1], y, w, 150, "Tokens", ["\"unhappiness!\" ->", "un | happi | ness | !", "4 tokens", "(illustrative split)"], "teal")
    c3 = b.card(xs[2], y, w, 150, "Vocabulary IDs", ["token -> integer ID", "Llama 3: 128,256", "unknown word: [UNK]", "byte-level: never"], "purple")
    c4 = b.card(xs[3], y, w, 150, "Embedding", ["ID -> dense vector", "fox: [1.28, -0.20,", "-0.16, ...]", "d = 4096 in Llama 3 8B"], "orange")
    b.arrow(c1.right(), c2.left(), label="split")
    b.arrow(c2.right(), c3.left(), label="look up")
    b.arrow(c3.right(), c4.left(), label="row of E")

    b.group(20, 360, 520, 260, "Part 2: how language models work", "green")
    lm = b.card(40, 405, 230, 190, "Language model", ["P(next | previous)", "\"standing on the\"", "sidewalk: high", "banana: low"], "green")
    ar = b.card(290, 405, 230, 190, "Autoregressive", ["\"So long and", "thanks for\"", "-> all -> the -> fish", "one pass per token"], "green")
    b.arrow(lm.right(), ar.left(), label="repeat")

    b.group(560, 360, 520, 260, "Part 3: what LLMs are used for", "pink")
    nlu = b.card(580, 405, 230, 190, "NLU", ["understand", "classification,", "NER, POS tagging", "\"Is this review", "positive?\""], "pink")
    nlg = b.card(830, 405, 230, 190, "NLG", ["generate", "translation,", "summarization, QA", "\"Write a reply\""], "yellow")
    b.arrow(c4.bottom(), lm.top(), via=[(c4.cx, 340), (lm.cx, 340)], label="vectors in")
    b.arrow(ar.bottom(), nlu.bottom(0.3), via=[(ar.cx, 625), (580 + 230 * 0.3, 625)], label="answer = next tokens", label_at=0.6)
    return b


@board("nlp-primer-lookup-and-cosine")
def nlp_worked():
    b = Board(1100, 700, "Two calculations: a row lookup and a cosine", "The numbers of the worked example, steps 1 to 8")
    b.group(20, 95, 500, 585, "Steps 1 to 3: one-hot x E", "purple")
    b.card(40, 140, 460, 80, "1. one-hot for \"fox\" (ID 2)", ["vocab [brown, dog, fox, jumps]", "fox = [0, 0, 1, 0]"], "purple")
    rows = [["ID", "token", "d1", "d2", "d3"],
            ["0", "brown", "0.34", "-0.18", "-0.17"],
            ["1", "dog", "0.92", "1.58", "1.30"],
            ["2", "fox", "1.28", "-0.20", "-0.16"],
            ["3", "jumps", "-0.40", "0.97", "-1.15"]]
    rh = 32
    rect(b, 60, 290 + 3 * rh, 420, rh, PALETTE["orange"]["fill"], PALETTE["orange"]["stroke"], 2.4, 3)
    b.table(60, 290, [60, 90, 90, 90, 90], rows, "purple", size=13, row_h=rh, zebra=False)
    raw_text(b, 270, 274, "2. embedding matrix E (|V| = 4, d = 3)", 13, PALETTE["purple"]["text"], weight="700")
    res = b.card(40, 500, 460, 150, "3. one-hot x E = row 2", ["0 x row 0 + 0 x row 1", "+ 1 x row 2 + 0 x row 3", "= [1.28, -0.20, -0.16]", "a multiplication that is", "really a lookup"], "orange")
    b.arrow((270, 290 + 5 * rh), res.top(), label="keep row 2")

    b.group(550, 95, 530, 585, "Steps 4 to 8: cosine similarity", "blue")
    b.card(570, 140, 490, 100, "4. vectors (royal, person, fruit)", ["king   = [0.9, 0.8, 0.1]", "queen  = [0.85, 0.75, 0.2]", "banana = [0.05, 0.1, 0.95]"], "blue", align="left")
    k = b.card(570, 270, 235, 230, "king vs queen", ["5. dot = 0.765", "+ 0.600 + 0.020", "= 1.385", "6. |king| = 1.208", "|queen| = 1.151", "7. 1.385 / 1.391", "= 0.996"], "green")
    n = b.card(825, 270, 235, 230, "king vs banana", ["8. dot = 0.045", "+ 0.080 + 0.095", "= 0.220", "|king| = 1.208", "|banana| = 0.957", "0.220 / (1.208", "x 0.957) = 0.190"], "red")
    b.card(570, 530, 490, 120, "cos = (a . b) / (|a| |b|)", ["only the direction counts:", "king vs 3 x king = 1.0", "king vs -king = -1.0", "two different one-hots = 0.0"], "yellow")
    return b


@board("intro-to-llms-pipeline")
def intro_big_picture():
    b = Board(1100, 600, "A decoder-only LLM, block by block", "Four building blocks, then a decoding step that loops")
    b.group(20, 95, 1060, 280, "The model: next-token probabilities", "blue")
    w, gap = 230, 40
    xs = [40 + i * (w + gap) for i in range(4)]
    t = b.card(xs[0], 140, w, 140, "1. Tokenizer", ["text -> tokens -> IDs", "BPE and", "byte-level BPE"], "teal")
    e = b.card(xs[1], 140, w, 140, "2. Embeddings", ["ID -> vector", "+ positional", "information"], "purple")
    s = b.card(xs[2], 140, w, 160, "3. Transformer stack", ["attention:", "talk between tokens", "FFN: think per token", "residual: add to X,", "never replace"], "blue")
    h = b.card(xs[3], 140, w, 140, "4. LM head", ["vector -> softmax", "over the vocabulary", "probabilities sum to 1"], "orange")
    b.arrow(t.right(), e.left(), label="IDs")
    b.arrow(e.right(), s.left(), label="vectors")
    b.arrow(s.right(), h.left(), label="final X")

    b.group(20, 405, 1060, 175, "Decoding: probabilities -> text", "green")
    g = b.card(40, 450, 320, 110, "greedy", ["take the most probable token", "same output every run"], "green")
    sm = b.card(390, 450, 320, 110, "sampling", ["draw by probability", "different output per run"], "yellow")
    ex = b.card(740, 450, 320, 110, "one step", ["\"So long and thanks for\"", "-> \"all\""], "grey")
    b.arrow(h.bottom(), (h.cx, 450), label="P(next)")
    b.arrow((20, 492), t.left(0.7), via=[(10, 492), (10, 140 + 140 * 0.7)], label="append, repeat", label_dx=52)
    return b


@board("intro-to-llms-chain-rule")
def intro_worked():
    b = Board(1100, 660, "Scoring a sentence with bigram counts", "Corpus of 4 sentences; each factor is P(word | previous word)")
    b.group(20, 95, 420, 540, "Counts that carry a choice", "purple")
    rows = [["previous", "what follows", "P used"],
            ["<s>", "all 2, i 1, three 1", "all 0.5"],
            ["sudden", "i 1, the 1", "i 0.5"],
            ["notice", "three 1, the 1", "three 0.5"],
            ["guys", "standing 1, walk 1", "standing 0.5"],
            ["the", "sidewalk 2, bus 2,\ncorner 1", "sidewalk 0.4"]]
    b.table(35, 140, [85, 195, 110], rows, "purple", size=12)
    b.card(40, 380, 380, 140, "every other step = 1.0", ["all -> of, of -> a, a -> sudden,", "i -> notice, three -> guys,", "standing -> on, on -> the,", "sidewalk -> </s>"], "grey")

    b.group(470, 95, 610, 540, "The chain rule, factor by factor", "blue")
    steps = [("<s> -> all", "0.5", "0.500"), ("sudden -> i", "0.5", "0.250"),
             ("notice -> three", "0.5", "0.125"), ("guys -> standing", "0.5", "0.0625"),
             ("the -> sidewalk", "0.4", "0.025")]
    y = 140
    prev = None
    for name, p, run in steps:
        c = b.card(490, y, 330, 48, f"{name}   x {p}", [], "blue", size=12)
        r = b.pill(860, y + 12, f"running {run}", "green")
        if prev:
            b.arrow(prev.bottom(), c.top())
        prev = c
        y += 72
    b.card(490, 500, 570, 110, "real sentence: P = 0.025", ["0.5 x 0.5 x 0.5 x 0.5 x 0.4 = 0.025", "scrambled \"on guys all ...\": <s> -> on never seen,", "so one factor is 0 and P = 0.0"], "red")
    return b


@board("landscape-three-families")
def land_big_picture():
    b = Board(1100, 640, "One block, three wirings", "Which tokens each token may see decides what the model is good at")
    top = b.card(400, 95, 300, 50, "Transformer", [], "dark", size=14)
    cols = [
        (40, "orange", "Encoder-only", ["bidirectional attention", "objective: MLM", "BERT, RoBERTa"], ["classification, NER,", "sentiment"]),
        (395, "blue", "Decoder-only", ["causal attention", "objective: CLM", "GPT, Llama"], ["dialogue, code,", "stories"]),
        (750, "purple", "Encoder-decoder", ["bidirectional encoder,", "causal decoder +", "cross-attention", "objective: seq2seq,", "span corruption", "T5, BART"], ["translation,", "summarisation"]),
    ]
    w = 310
    for x, color, title, lines, best in cols:
        c = b.card(x, 195, w, 170, title, lines, color)
        d = b.card(x, 395, w, 76, "best at", best, color, dashed=True)
        b.arrow(top.bottom(), c.top(), color=color)
        b.arrow(c.bottom(), d.top())
    b.group(20, 495, 1060, 125, "Openness, a separate axis", "grey")
    b.card(40, 535, 320, 70, "closed", ["GPT, Gemini, Claude: API only"], "red")
    b.card(390, 535, 320, 70, "open-weight", ["Llama, DeepSeek, Qwen: weights"], "yellow")
    b.card(740, 535, 320, 70, "open-source", ["OLMo: weights and data"], "green")
    return b


@board("landscape-three-masks")
def land_worked():
    b = Board(1100, 700, "Three masks for \"the cat sat down\" and \"le chat assis\"", "1 = may look at, 0 = hidden; rows are the query token")
    src = ["the", "cat", "sat", "down"]
    tgt = ["le", "chat", "assis"]
    full = [[1] * 4 for _ in range(4)]
    tri = [[1 if j <= i else 0 for j in range(4)] for i in range(4)]
    cross = [[1] * 4 for _ in range(3)]
    b.group(20, 95, 340, 330, "1. Bidirectional (encoder)", "orange")
    grid(b, 34, 160, src, src, full, "orange", cell=48)
    b.pill(190, 390, "16 of 16 visible", "orange", size=12, anchor="middle")
    b.group(380, 95, 340, 330, "2. Causal (decoder)", "blue")
    grid(b, 394, 160, src, src, tri, "blue", cell=48)
    b.pill(550, 390, "1 + 2 + 3 + 4 = 10 of 16", "blue", size=12, anchor="middle")
    b.group(740, 95, 340, 330, "3. Cross (target -> source)", "purple")
    grid(b, 754, 160, tgt, src, cross, "purple", cell=48)
    b.pill(910, 390, "12 of 12 visible", "purple", size=12, anchor="middle")

    b.group(20, 455, 1060, 225, "4. The causal mask applied to the row of \"cat\"", "green")
    s = b.card(40, 500, 280, 150, "scores for \"cat\"", ["the:  0", "cat:  0.707", "sat:  -inf (hidden)", "down: -inf (hidden)"], "grey", align="left")
    m = b.card(410, 500, 280, 150, "softmax", ["e^0 / (e^0 + e^0.707)", "= 1 / (1 + 2.028)", "= 0.330", "e^-inf = 0 exactly"], "yellow")
    r = b.card(780, 500, 280, 150, "weights for \"cat\"", ["the:  0.330", "cat:  0.670", "sat:  0", "down: 0", "sum = 1"], "green", align="left")
    b.arrow(s.right(), m.left(), label="mask")
    b.arrow(m.right(), r.left(), label="normalise")
    return b


def main(names):
    todo = names or list(BOARDS)
    for name in todo:
        key = next(k for k, v in NAMES.items() if k == name or v == name or v.endswith(name))
        path = BOARDS[key]().save(OUT / f"{NAMES[key]}.svg")
        print(path.relative_to(OUT.parents[2]))


if __name__ == "__main__":
    main(sys.argv[1:])
