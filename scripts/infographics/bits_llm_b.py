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


@board("tokenization-two-phases")
def tok_two_phases():
    b = Board(1160, 700, "A tokenizer is trained once, then reused on every input",
              "Learner on the left, segmenter on the right; the base alphabet decides whether [UNK] can appear")
    b.group(20, 95, 540, 400, "Once, at training time: token learner", "orange")
    corpus = b.card(45, 140, 490, None, "Word counts after pre-tokenizing",
                    ["hug 10   pug 5   pun 12   bun 4   hugs 5"], "orange")
    loop = b.card(45, 245, 490, None, "BPE loop",
                  ["count adjacent pairs, weighted by word count",
                   "merge the most frequent pair into a new token",
                   "recount, repeat until the size or min-frequency limit"], "yellow")
    learned = b.card(45, 385, 490, None, "Output: vocabulary + ordered merges",
                     ["10 symbols: b g h n p s u ug un hug",
                      "merges in order: ug, un, hug"], "green")
    b.arrow(corpus.bottom(), loop.top())
    b.arrow(loop.bottom(), learned.top(), label="stop")

    b.group(600, 95, 540, 400, "On every input: token segmenter", "blue")
    new = b.card(625, 140, 490, None, "New text", ["hugs  ->  h u g s"], "blue")
    replay = b.card(625, 245, 490, None, "Replay merges in learned order",
                    ["ug:  h ug s", "un:  no u n pair", "hug: hug s"], "teal")
    out = b.card(625, 385, 490, None, "Tokens, then IDs",
                 ["hug, s  ->  ids [10, 6] in the library run"], "purple")
    b.arrow(new.bottom(), replay.top())
    b.arrow(replay.bottom(), out.top())
    b.arrow(learned.right(0.5), replay.left(0.5), via=[(568, 438), (568, 305)], label="rules",
            color="green")

    b.group(20, 520, 1120, 160, "What the base alphabet changes: encoding mug", "grey")
    b.card(45, 565, 520, None, "Characters as base (7 symbols)",
           ["m was never seen, so mug -> [UNK], ug", "library ids [0, 8]"], "red")
    b.card(595, 565, 520, None, "Bytes as base (256 symbols)",
           ["m is byte-level symbol 76, so mug -> m, ug", "ids [76, 256], no unknown token possible"], "green")
    return b


@board("tokenization-merge-steps")
def tok_merge_steps():
    b = Board(1160, 730, "BPE on hug pug pun bun hugs, one merge at a time",
              "Counts are recomputed on the rewritten words before every choice")
    steps = [
        ("Step 1: count", ["(u, g)  20  <- merge", "(p, u)  17", "(u, n)  16", "(h, u)  15"], "ug",
         ["h ug (10)  p ug (5)", "p u n (12)  b u n (4)", "h ug s (5)"]),
        ("Step 2: recount", ["(u, n)  16  <- merge", "(h, ug) 15", "(p, u)  12", "(p, ug)  5"], "un",
         ["h ug (10)  p ug (5)", "p un (12)  b un (4)", "h ug s (5)"]),
        ("Step 3: recount", ["(h, ug) 15  <- merge", "(p, un) 12", "(p, ug)  5", "(ug, s)  5"], "hug",
         ["hug (10)  p ug (5)", "p un (12)  b un (4)", "hug s (5)"]),
    ]
    xs = [30, 410, 790]
    w = 340
    prev = None
    for x, (title, counts, new, words) in zip(xs, steps):
        c = b.card(x, 100, w, None, title, counts, "yellow", align="left")
        m = b.card(x, 265, w, None, f"new token: {new}", [], "green")
        wd = b.card(x, 345, w, None, "words afterwards", words, "blue", align="left")
        b.arrow(c.bottom(), m.top())
        b.arrow(m.bottom(), wd.top())
        if prev is not None:
            b.arrow(prev.right(0.5), c.left(0.5), via=[(x - 20, prev.y + prev.h / 2), (x - 20, c.y + c.h / 2)],
                    dashed=True, color="grey")
        prev = wd
    b.card(30, 480, 1100, None, "Why (p, u) never wins",
           ["17 at step 1, but merging ug turns pug into p ug, so only pun is left: 12 at step 2"], "red")

    b.group(30, 560, 530, 150, "Segmenting new words", "teal")
    b.card(50, 598, 490, None, "", ["bug   b u g    -> b ug", "hugs  h u g s  -> hug s",
                                     "mug   m u g    -> [UNK] ug"], "teal", align="left", size=13)
    b.group(600, 560, 530, 150, "Min frequency on the same corpus", "purple")
    b.card(620, 594, 490, None, "", ["0  -> 7 merges (every word one token)", "16 -> 2 merges: ug, un",
                                      "17 -> 1 merge:  ug", "21 -> 0 merges"], "purple", align="left", size=13)
    return b


@board("embeddings-pipeline")
def emb_pipeline():
    b = Board(1160, 640, "From token IDs to next-token probabilities",
              "Input preparation on the top row, the language modelling head on the bottom row")
    b.group(20, 95, 1120, 220, "Input preparation", "blue")
    text = b.card(40, 150, 220, None, "Text", ["fox jumps over dog"], "grey")
    ids = b.card(300, 150, 220, None, "Token IDs", ["[2, 3, 5, 1]", "fixed by the tokenizer"], "blue")
    look = b.card(560, 150, 260, None, "Look up rows of E", ["toy E: 6 x 3", "Llama 3 8B: 128,256 x 4096",
                                                              "X is n x d = 4 x 3"], "teal")
    pos = b.card(860, 150, 260, None, "Add position", ["x_i = E[id_i] + p_i", "learned, sinusoidal",
                                                         "(RoPE acts in attention)"], "purple")
    b.arrow(text.right(), ids.left(), label="tokenize")
    b.arrow(ids.right(), look.left(), label="index")
    b.arrow(look.right(), pos.left())

    b.group(20, 345, 1120, 270, "Transformer and LM head", "orange")
    blocks = b.card(860, 400, 260, None, "Transformer blocks", ["attention + FFN", "rows become contextual"], "orange")
    head = b.card(560, 400, 260, None, "LM head", ["logits u = h E^T", "tied: same matrix as E",
                                                    "1 x |V| at inference"], "yellow")
    soft = b.card(300, 400, 220, None, "Softmax", ["probabilities y", "sum to 1"], "green")
    nxt = b.card(40, 400, 220, None, "Next token", ["greedy: argmax", "or sample from y"], "red")
    b.arrow(pos.bottom(), blocks.top())
    b.arrow(blocks.left(), (head.x + head.w, blocks.cy), label="h")
    b.arrow((head.x, blocks.cy), (soft.x + soft.w, blocks.cy))
    b.arrow((soft.x, blocks.cy), (nxt.x + nxt.w, blocks.cy))
    b.arrow(nxt.bottom(), ids.bottom(0.2), via=[(nxt.cx, 600), (10, 600), (10, 330),
                                                (ids.x + ids.w * 0.2, 330)],
            label="append and repeat", dashed=True, color="red", label_at=0.5)
    b.text(580, 585, "context length caps prompt + generated tokens", 12, FAINT)
    return b


@board("embeddings-worked-example")
def emb_worked():
    b = Board(1160, 660, "fox jumps over dog, by hand",
              "Rows of E are picked by ID, then the same rows score every next token")
    b.text(200, 112, "Embedding table E (6 x 3)", 14, "blue", "700")
    b.table(30, 125, [50, 90, 80, 80, 80], [
        ["ID", "token", "dim1", "dim2", "dim3"],
        ["0", "brown", "0.34", "-0.18", "-0.17"],
        ["1", "dog", "0.92", "1.58", "1.30"],
        ["2", "fox", "1.28", "-0.20", "-0.16"],
        ["3", "jumps", "-0.40", "0.97", "-1.15"],
        ["4", "lazy", "-1.16", "0.33", "-0.63"],
        ["5", "over", "-2.84", "-0.78", "-1.41"],
    ], header_color="blue", size=13)
    b.text(800, 112, "Input X, stacked in order (4 x 3)", 14, "teal", "700")
    x_tab = b.table(640, 125, [90, 80, 80, 80], [
        ["token", "dim1", "dim2", "dim3"],
        ["fox", "1.28", "-0.20", "-0.16"],
        ["jumps", "-0.40", "0.97", "-1.15"],
        ["over", "-2.84", "-0.78", "-1.41"],
        ["dog", "0.92", "1.58", "1.30"],
    ], header_color="teal", size=13)
    b.arrow((420, 200), (630, 200), label="ids [2, 3, 5, 1]", color="teal")
    b.card(640, 315, 330, None, "One-hot view", ["fox = [0, 0, 1, 0, 0, 0]", "one-hot x E = row 2, exactly"],
           "grey")

    b.group(30, 430, 1100, 210, "LM head: score every row against h = [1.0, 0.5, 0.0]", "orange")
    b.card(50, 475, 330, None, "Two logits by hand", ["dog:   1.0 x 0.92 + 0.5 x 1.58", "       = 1.71",
                                                       "brown: 0.34 - 0.09 = 0.25"], "yellow", align="left")
    b.table(420, 475, [110, 90, 90, 90, 90, 90, 90], [
        ["token", "brown", "dog", "fox", "jumps", "lazy", "over"],
        ["logit", "0.25", "1.71", "1.18", "0.085", "-0.995", "-3.23"],
        ["prob", "0.111", "0.478", "0.281", "0.094", "0.032", "0.003"],
    ], header_color="orange", size=13)
    b.text(775, 610, "softmax: dog is the most likely next token, 0.478", 13, "green", "700")
    return b


def main(names):
    todo = names or list(BOARDS)
    for name in todo:
        key = next(k for k, v in NAMES.items() if k == name or v == name or v.endswith(name))
        path = BOARDS[key]().save(OUT / f"{NAMES[key]}.svg")
        print(path.relative_to(OUT.parents[2]))


if __name__ == "__main__":
    main(sys.argv[1:])
