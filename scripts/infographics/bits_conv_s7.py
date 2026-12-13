import math
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch, Rectangle

OUT = Path(__file__).resolve().parents[2] / "static/img/bits-conv"
BLUE, ORANGE, GREEN, PURPLE, RED, GREY, INK, FAINT = "#2a78d6", "#eb6834", "#1baf7a", "#7048e8", "#e03131", "#adb5bd", "#343a40", "#868e96"
plt.rcParams.update({"font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False, "font.size": 11})

P1 = "Retrieval augmented generation, or RAG, finds the right passages first and then asks a language model to answer from them. The retrieved text is pasted into the prompt as evidence. Good answers depend on both retrieval accuracy and generation quality."
P2 = "Coffee brewing is a ritual for many people every morning. The water must be hot but never boiling. Freshly ground beans make the cup taste far better. A slow pour lets the grounds bloom evenly first."
P3 = "Chunking splits a long document into pieces small enough to embed. Choosing the right size, overlap and boundary rule decides what a retriever can find. A chunk that mixes several topics blurs its own vector, so cut with care."
PARAS = [P1, P2, P3]
PCOL = [BLUE, ORANGE, GREEN]
PNAME = ["RAG", "coffee", "chunking"]


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name, dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def tf_part(f, length, avg, k1=1.5, b=0.75):
    return f * (k1 + 1) / (f + k1 * (1 - b + b * length / avg))


def pq_split():
    fig, ax = plt.subplots(figsize=(10, 4.6))
    ax.set_xlim(0, 20)
    ax.set_ylim(0, 9)
    ax.axis("off")
    rng = np.random.default_rng(3)
    vals = np.round(rng.uniform(0.0, 1.0, 16), 2)
    ax.text(0, 8.4, "One vector with 16 numbers, 4 bytes each: 64 bytes", fontsize=12, color=INK, weight="bold")
    cols = [BLUE, ORANGE, GREEN, PURPLE]
    for i, v in enumerate(vals):
        g = i // 4
        ax.add_patch(Rectangle((0.5 + i * 1.15, 6.3), 1.05, 1.2, facecolor=cols[g], alpha=0.18, edgecolor=cols[g], lw=1.5))
        ax.text(0.5 + i * 1.15 + 0.52, 6.9, f"{v:.2f}", ha="center", va="center", fontsize=9)
    for g in range(4):
        x0 = 0.5 + g * 4.6
        ax.annotate("", xy=(x0 + 2.2, 4.4), xytext=(x0 + 2.2, 6.2), arrowprops=dict(arrowstyle="->", color=cols[g], lw=2))
        ax.text(x0 + 2.2, 7.75, f"sub-vector {g + 1}\n4 numbers", ha="center", fontsize=9.5, color=cols[g])
        ax.add_patch(FancyBboxPatch((x0 + 0.2, 3.0), 4.0, 1.3, boxstyle="round,pad=0.05", facecolor="white", edgecolor=cols[g], lw=2))
        ax.text(x0 + 2.2, 3.65, f"nearest of 256\ncentroids: ID {[109, 30, 18, 204][g]}", ha="center", va="center", fontsize=9.5, color=cols[g])
        ax.add_patch(Rectangle((x0 + 1.4, 1.2), 1.6, 1.1, facecolor=cols[g], edgecolor="none"))
        ax.text(x0 + 2.2, 1.75, "1 byte", ha="center", va="center", color="white", weight="bold")
        ax.annotate("", xy=(x0 + 2.2, 2.35), xytext=(x0 + 2.2, 3.0), arrowprops=dict(arrowstyle="->", color=cols[g], lw=2))
    ax.text(0, 0.25, "The stored code is 4 bytes: 16 times smaller. A 128-number vector (512 bytes) becomes the same 4 bytes: 128 times smaller.", fontsize=11, color=INK)
    save(fig, "s7-pq-split.png")


def bm25_saturation():
    f = np.arange(0, 101)
    raw = f
    bm = np.array([tf_part(x, 50, 50, b=0) if x else 0 for x in f])
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [1.35, 1]})
    a1.plot(f, bm, color=BLUE, lw=3, label="BM25 term part (k1 = 1.5)")
    a1.axhline(2.5, color=RED, ls="--", lw=1.5)
    a1.text(52, 2.58, "ceiling = k1 + 1 = 2.5", color=RED)
    for x in (1, 3, 10, 100):
        a1.plot([x], [tf_part(x, 50, 50, b=0)], "o", color=ORANGE, ms=8)
        a1.annotate(f"f = {x}: {tf_part(x, 50, 50, b=0):.2f}", (x, tf_part(x, 50, 50, b=0)), textcoords="offset points", xytext=((-80, -20) if x == 100 else (8, -16 if x > 1 else 8)), fontsize=9.5)
    a1.set_xlabel("times the word 'cat' appears in the document")
    a1.set_ylabel("score contribution")
    a1.set_ylim(0, 2.9)
    a1.set_title("Each repeat adds less (the pizza curve)", loc="left", weight="bold")
    a1.legend(loc="lower right", frameon=False)
    slices = np.arange(1, 11)
    happy = np.array([tf_part(s, 50, 50, b=0) for s in slices])
    gain = np.diff(np.concatenate([[0], happy]))
    a2.bar(slices, gain, color=ORANGE)
    a2.set_xlabel("slice of pizza")
    a2.set_ylabel("extra happiness from this slice")
    a2.set_xticks(slices)
    a2.set_title("The 10th slice adds almost nothing", loc="left", weight="bold")
    save(fig, "s7-bm25-saturation.png")


def bm25_length():
    pages = [1, 10, 100]
    words = [50 * p for p in pages]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.2))
    a1.bar([str(p) + " page" + ("s" if p > 1 else "") for p in pages], [3, 3, 3], color=GREY)
    a1.set_title("Raw count: 3 in all three", loc="left", weight="bold", fontsize=11)
    a1.set_ylabel("raw term frequency")
    a1.set_ylim(0, 4)
    for i in range(3):
        a1.text(i, 3.1, "3", ha="center", weight="bold")
    b0 = [tf_part(3, w, 250, b=0) for w in words]
    b75 = [tf_part(3, w, 250, b=0.75) for w in words]
    x = np.arange(3)
    a2.bar(x - 0.2, b0, 0.4, color=GREY, label="b = 0 (no length rule)")
    a2.bar(x + 0.2, b75, 0.4, color=BLUE, label="b = 0.75")
    for i in range(3):
        a2.text(x[i] + 0.2, b75[i] + 0.05, f"{b75[i]:.2f}", ha="center", fontsize=10)
        a2.text(x[i] - 0.2, b0[i] + 0.05, f"{b0[i]:.2f}", ha="center", fontsize=10)
    a2.set_xticks(x)
    a2.set_xticklabels(["1 page", "10 pages", "100 pages"])
    a2.set_ylim(0, 2.6)
    a2.set_title("BM25 score part: long documents fall", loc="left", weight="bold", fontsize=11)
    a2.legend(frameon=False, loc="upper right")
    save(fig, "s7-bm25-length.png")


def score_scales():
    fig, axes = plt.subplots(3, 1, figsize=(10, 4.6))
    ax = axes[0]
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.text(0, 0.78, "Evaluator A (marks out of 10)", color=BLUE, weight="bold")
    for v in (3, 5, 7, 9):
        ax.plot([v * 10], [0.3], "o", color=BLUE, ms=10)
        ax.text(v * 10, 0.5, str(v), ha="center", color=BLUE)
    ax.plot([0, 100], [0.3, 0.3], color=BLUE, lw=1)
    ax = axes[1]
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.text(0, 0.78, "Evaluator B (marks out of 100)", color=ORANGE, weight="bold")
    for v, dx in ((49, -2.5), (50, 2.5), (82, 0), (98, 0)):
        ax.plot([v], [0.3], "o", color=ORANGE, ms=10)
        ax.text(v + dx, 0.5, str(v), ha="center", color=ORANGE)
    ax.plot([0, 100], [0.3, 0.3], color=ORANGE, lw=1)
    ax = axes[2]
    ax.set_xlim(-1.2, 12)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.text(-1.2, 0.97, "Hybrid search: cosine lives between -1 and 1, BM25 between 0 and infinity", color=INK, weight="bold")
    ax.plot([-1, 1], [0.4, 0.4], color=GREEN, lw=8, solid_capstyle="round")
    ax.text(0, 0.12, "cosine: -1 to 1", ha="center", color=GREEN)
    ax.plot([0, 11.5], [0.62, 0.62], color=PURPLE, lw=8, solid_capstyle="butt")
    ax.annotate("", xy=(12, 0.62), xytext=(11.4, 0.62), arrowprops=dict(arrowstyle="->", color=PURPLE, lw=3))
    ax.text(6, 0.76, "BM25: 4.519, 5.612, 3.122 ... no upper limit", ha="center", color=PURPLE)
    fig.suptitle("Two scorers, two scales: adding the raw numbers is meaningless", x=0.02, ha="left", weight="bold")
    save(fig, "s7-score-scales.png")


def rrf_bars():
    docs = {"A": (1, 2), "B": (3, 1), "C": (2, 5), "D": (5, 3), "E": (4, None), "F": (None, 4)}
    score = {d: sum(1 / (60 + r) for r in rr if r) for d, rr in docs.items()}
    order = sorted(score, key=lambda d: -score[d])
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [1, 1.3]})
    a1.axis("off")
    a1.set_xlim(0, 10)
    a1.set_ylim(0, 8)
    a1.text(0, 7.4, "Rank in each list (k = 60)", weight="bold")
    a1.text(3.8, 6.6, "dense", color=BLUE, ha="center", weight="bold")
    a1.text(6.4, 6.6, "sparse", color=ORANGE, ha="center", weight="bold")
    for i, d in enumerate(docs):
        y = 5.6 - i * 0.95
        a1.text(1.2, y, d, weight="bold", ha="center")
        for j, (r, c) in enumerate(zip(docs[d], (BLUE, ORANGE))):
            x = 3.8 + j * 2.6
            if r:
                a1.add_patch(plt.Circle((x, y + 0.12), 0.38, color=c, alpha=0.85))
                a1.text(x, y + 0.12, str(r), ha="center", va="center", color="white", weight="bold")
            else:
                a1.text(x, y + 0.12, "none", ha="center", va="center", color=GREY)
    cols = [GREEN if d in ("A", "B", "C", "D") else GREY for d in order]
    a2.barh(order[::-1], [score[d] for d in order][::-1], color=cols[::-1])
    for i, d in enumerate(order[::-1]):
        a2.text(score[d] + 0.0004, i, f"{score[d]:.5f}", va="center", fontsize=10)
    a2.set_xlim(0, 0.04)
    a2.set_xlabel("RRF score = sum of 1 / (60 + rank)")
    a2.set_title("A wins: both lists like it. E and F are in one list only", loc="left", weight="bold", fontsize=11)
    save(fig, "s7-rrf-bars.png")


def vector_record():
    fig, ax = plt.subplots(figsize=(10.5, 4.4))
    ax.axis("off")
    ax.set_xlim(0, 21)
    ax.set_ylim(0, 9)
    ax.text(0, 8.4, "What a vector database stores for every chunk", weight="bold", fontsize=12)
    headers = ["id", "chunk text", "vector (384 numbers)", "metadata"]
    xs = [0.2, 2.2, 9.2, 16.4]
    ws = [1.8, 6.8, 7.0, 4.4]
    cols = [GREY, BLUE, ORANGE, GREEN]
    for h, x, w, c in zip(headers, xs, ws, cols):
        ax.add_patch(Rectangle((x, 6.4), w, 1.2, facecolor=c, edgecolor="white"))
        ax.text(x + w / 2, 7.0, h, ha="center", va="center", color="white", weight="bold")
    rows = [
        ("37", "The encoder maps each token ...", "0.021 -0.114 0.087 ... -0.045", "attention paper, p5"),
        ("38", "Self-attention relates every ...", "-0.067 0.031 0.140 ... 0.012", "attention paper, p5"),
        ("39", "Multi-head attention runs h ...", "0.009 0.052 -0.101 ... 0.064", "attention paper, p6"),
    ]
    for i, r in enumerate(rows):
        y = 5.0 - i * 1.4
        for t, x, w, c in zip(r, xs, ws, cols):
            ax.add_patch(Rectangle((x, y), w, 1.2, facecolor=c, alpha=0.12, edgecolor=c))
            ax.text(x + 0.15, y + 0.6, t, va="center", fontsize=8.8, family="DejaVu Sans Mono" if c == ORANGE else "DejaVu Sans")
    ax.text(0.2, 0.55, "Query vector must also have 384 numbers: the same model, the same dimension, or cosine similarity cannot be computed.", fontsize=10.5, color=INK)
    save(fig, "s7-vector-record.png")


def token_strip(ax, tokens_para, y, height, label=None):
    for i, p in enumerate(tokens_para):
        ax.add_patch(Rectangle((i, y), 1, height, facecolor=PCOL[p], alpha=0.35, edgecolor="white", lw=0.6))
    if label:
        ax.text(-1.5, y + height / 2, label, ha="right", va="center", fontsize=10)


def chunk_ranges(n, size, overlap=0):
    stride = size - overlap
    out, i = [], 0
    while i < n:
        out.append((i, min(i + size, n)))
        if i + size >= n:
            break
        i += stride
    return out


def draw_ranges(ax, ranges, y, label):
    pal = [BLUE, ORANGE, GREEN, PURPLE, RED, "#868e96"]
    for k, (a, b) in enumerate(ranges):
        yy = y - (0.35 if k % 2 else 0) if len(ranges) > 4 and "overlap" in label else y
        ax.add_patch(Rectangle((a, yy), b - a, 0.28, facecolor=pal[k % len(pal)], alpha=0.9, edgecolor="white"))
        ax.text((a + b) / 2, yy + 0.14, str(b - a), ha="center", va="center", color="white", fontsize=8, weight="bold")
    ax.text(-1.5, y + 0.14, label, ha="right", va="center", fontsize=9.5)


def chunk_fixed():
    lens = [len(p.split()) for p in PARAS]
    owner = [i for i, n in enumerate(lens) for _ in range(n)]
    n = len(owner)
    fig, ax = plt.subplots(figsize=(12, 4.6))
    ax.set_xlim(-16, n + 1)
    ax.set_ylim(-3.0, 4.3)
    ax.axis("off")
    token_strip(ax, owner, 3.0, 0.8, "the document\n115 tokens")
    start = 0
    for i, ln in enumerate(lens):
        ax.text(start + ln / 2, 4.0, f"paragraph {i + 1}: {PNAME[i]} ({ln})", ha="center", color=PCOL[i], weight="bold", fontsize=10)
        start += ln
    draw_ranges(ax, chunk_ranges(n, 50), 2.0, "fixed size 50")
    draw_ranges(ax, chunk_ranges(n, 36), 1.2, "fixed size 36")
    draw_ranges(ax, chunk_ranges(n, 20, 6), 0.4, "size 20, overlap 6")
    ax.text(0, -0.6, "Chunk 1 of the first row ends in the middle of the coffee paragraph, so the coffee text drags a retrieval sentence along.", fontsize=10.5)
    ax.text(0, -1.2, "With overlap 6, every cut repeats the last 6 tokens of the chunk before, so a cut sentence still has its start next to its end.", fontsize=10.5)
    ax.text(0, -1.8, "Cuts fall at token 50, 100 (size 50), at 36, 72, 108 (size 36) and every 14 tokens (size 20, overlap 6, stride 14).", fontsize=10.5)
    save(fig, "s7-chunk-fixed.png")


def recursive_pieces(size):
    def sentences(p):
        return re.split(r"(?<=[.!?])\s+", p)

    pieces = []
    for pi, p in enumerate(PARAS):
        if len(p.split()) <= size:
            pieces.append((pi, len(p.split()), "paragraph"))
        else:
            for s in sentences(p):
                pieces.append((pi, len(s.split()), "sentence"))
    chunks, cur = [], []
    for pi, n, kind in pieces:
        if cur and sum(c[1] for c in cur) + n > size:
            chunks.append(cur)
            cur = []
        cur.append((pi, n, kind))
    if cur:
        chunks.append(cur)
    return chunks


def chunk_recursive():
    lens = [len(p.split()) for p in PARAS]
    owner = [i for i, n in enumerate(lens) for _ in range(n)]
    n = len(owner)
    fig, ax = plt.subplots(figsize=(12, 4.8))
    ax.set_xlim(-14, n + 1)
    ax.set_ylim(-1.2, 5.0)
    ax.axis("off")
    token_strip(ax, owner, 4.0, 0.7, "the document")
    for r, size in enumerate((100, 60, 37)):
        y = 3.0 - r * 1.0
        pos = 0
        for ci, ch in enumerate(recursive_pieces(size)):
            tot = sum(c[1] for c in ch)
            ax.add_patch(Rectangle((pos, y), tot, 0.6, facecolor=PCOL[ch[0][0]], alpha=0.9, edgecolor="white", lw=1.5))
            ax.text(pos + tot / 2, y + 0.3, str(tot), ha="center", va="center", color="white", fontsize=8, weight="bold")
            pos += tot
        ax.text(-1.5, y + 0.3, f"recursive, limit {size}", ha="right", va="center", fontsize=10)
    ax.text(0, -0.1, "A chunk never cuts a paragraph if the paragraph fits. At limit 100 the first two paragraphs share a chunk.", fontsize=10.5)
    ax.text(0, -0.7, "At limit 37 the first and last paragraphs no longer fit, so they are split at sentence ends. No sentence is cut.", fontsize=10.5)
    save(fig, "s7-chunk-recursive.png")


def chunk_count():
    n, size, ov = 10000, 512, 77
    stride = size - ov
    k = math.ceil((n - size) / stride) + 1
    fig, ax = plt.subplots(figsize=(12, 3.9))
    ax.set_xlim(-300, n + 300)
    ax.set_ylim(-1.6, 4.4)
    ax.axis("off")
    ax.add_patch(Rectangle((0, 3.2), n, 0.7, facecolor=GREY, alpha=0.5, edgecolor="none"))
    ax.text(n / 2, 3.55, "document: N = 10,000 tokens", ha="center", va="center", weight="bold")
    for i in range(k):
        a = i * stride
        b = min(a + size, n)
        row = i % 3
        ax.add_patch(Rectangle((a, 2.2 - row * 0.8), b - a, 0.55, facecolor=[BLUE, ORANGE, GREEN][row], alpha=0.85, edgecolor="white"))
    ax.text(0, -1.0, f"chunk size 512, overlap 15% = 76.8 (the class rounds to 77), stride = 512 - 77 = {stride}", fontsize=11)
    ax.text(0, -1.5, f"chunks = (10,000 - 512) / {stride} + 1 = 22.81, rounded up to {k}", fontsize=11, weight="bold")
    ax.text(n, 3.95, f"{k} windows", ha="right", color=INK, fontsize=10)
    save(fig, "s7-chunk-count.png")


def cutoff_timeline():
    fig, ax = plt.subplots(figsize=(11, 3.4))
    ax.set_xlim(2019.5, 2026.5)
    ax.set_ylim(-1, 3)
    ax.axis("off")
    ax.plot([2020, 2026], [1, 1], color=INK, lw=2)
    for y in range(2020, 2027):
        ax.plot([y, y], [0.9, 1.1], color=INK)
        ax.text(y, 0.55, str(y), ha="center", fontsize=10)
    ax.add_patch(Rectangle((2020, 1.15), 2.04, 0.55, facecolor=BLUE, alpha=0.85))
    ax.text(2021.0, 1.42, "what the model read", color="white", ha="center", va="center", weight="bold")
    ax.plot([2022.04, 2022.04], [0.8, 2.2], color=RED, lw=3)
    ax.text(2022.04, 2.35, "training stops: January 2022", color=RED, ha="center", weight="bold")
    ax.plot([2023.9], [1], "o", color=ORANGE, ms=14)
    ax.text(2023.9, 1.9, "Cricket World Cup 2023", color=ORANGE, ha="center", weight="bold")
    ax.annotate("", xy=(2023.8, 1.05), xytext=(2022.1, 1.05), arrowprops=dict(arrowstyle="<->", color=GREY, lw=1.5))
    ax.text(2022.95, 0.12, "nothing in the book about this", ha="center", color=GREY, fontsize=10)
    ax.text(2025.0, 1.4, "Ask: who won?\nHonest: 'has not occurred yet'\nor made up: 'India won'", fontsize=10, color=INK, va="center")
    save(fig, "s7-cutoff-timeline.png")


def exact_code():
    fig, ax = plt.subplots(figsize=(10, 4.6))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6)
    ax.axis("off")
    pts = {"ERR-4521": (5.0, 3.2), "ERR-4512": (5.6, 3.5), "ERR-4052": (4.4, 2.7), "ERR-3052": (4.2, 3.7), "ERR-4251": (5.5, 2.6), "VPN guide": (7.8, 4.5), "token reset": (8.2, 1.6)}
    for name, (x, y) in pts.items():
        hot = name.startswith("ERR")
        ax.plot([x], [y], "o", ms=16 if hot else 12, color=ORANGE if hot else BLUE, alpha=0.85)
        ax.text(x, y - 0.5, name, ha="center", fontsize=9.5, color=INK)
    circle = plt.Circle((5.0, 3.2), 1.45, fill=False, ls="--", color=RED, lw=2)
    ax.add_patch(circle)
    ax.text(5.0, 5.0, "dense search returns this whole neighbourhood:\nevery error code is a nearby point", ha="center", color=RED, fontsize=10.5)
    ax.text(0.2, 0.75, "Meaning space: the query ERR-4521 sits among codes that look alike.", fontsize=10.5)
    ax.text(0.2, 0.25, "Keyword (sparse) search matches the exact string 4521 and returns only the document that contains it.", fontsize=10.5, weight="bold")
    save(fig, "s7-exact-code.png")


def pq_memory():
    fig, ax = plt.subplots(figsize=(9, 3.6))
    labels = ["5,000 vectors, 16 floats each", "same vectors as 4-byte codes", "codes plus 4 codebooks"]
    vals = [320000, 20000, 36384]
    cols = [GREY, GREEN, BLUE]
    ax.barh(labels[::-1], vals[::-1], color=cols[::-1])
    for i, v in enumerate(vals[::-1]):
        ax.text(v + 4000, i, f"{v:,} bytes", va="center")
    ax.set_xlim(0, 400000)
    ax.set_xlabel("memory in bytes (printed by the code in this chapter)")
    ax.set_title("Product quantisation: 320,000 bytes become 36,384 even with the codebooks", loc="left", weight="bold", fontsize=11)
    save(fig, "s7-pq-memory.png")


def toy_store_query():
    import zlib

    def embed(text, dim=16):
        v = [0.0] * dim
        for w in re.findall(r"[a-z0-9]+", text.lower()):
            v[zlib.crc32(w.encode()) % dim] += 1.0
        n = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / n for x in v]

    chunks = [
        ("c1", "reset your VPN token ...", "it-help"),
        ("c2", "ERR 4521 certificate expired", "it-help"),
        ("c3", "annual leave carried forward", "hr-manual"),
        ("c4", "expense claims within 30 days", "hr-manual"),
    ]
    texts = {
        "c1": "To reset your VPN token open the portal and choose regenerate token.",
        "c2": "Error ERR 4521 means the VPN certificate has expired.",
        "c3": "Annual leave can be carried forward up to ten days.",
        "c4": "Expense claims must be filed within thirty days of travel.",
    }
    q = embed("VPN token reset")
    sims = {c: sum(a * b for a, b in zip(q, embed(texts[c]))) for c, _, _ in chunks}
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    cols = {"it-help": BLUE, "hr-manual": ORANGE}
    for ax, keep, title in ((a1, None, "No filter: rank all four"), (a2, "hr-manual", "Filter source = hr-manual first")):
        for i, (c, label, src) in enumerate(chunks[::-1]):
            on = keep is None or src == keep
            ax.barh(i, sims[c], color=cols[src] if on else "#dee2e6", alpha=0.95 if on else 1)
            ax.text(max(sims[c], 0.02) + 0.01, i, f"{sims[c]:.3f}" + ("" if on else "  filtered out"), va="center", fontsize=9.5, color=INK if on else FAINT)
        ax.set_yticks(range(4))
        ax.set_yticklabels([f"{c}  {l}" for c, l, _ in chunks[::-1]], fontsize=9)
        ax.set_xlim(0, 0.9)
        ax.set_xlabel("cosine with the query 'VPN token reset'")
        ax.set_title(title, loc="left", weight="bold", fontsize=11)
    save(fig, "s7-toy-store-query.png")


if __name__ == "__main__":
    pq_split()
    bm25_saturation()
    bm25_length()
    score_scales()
    rrf_bars()
    vector_record()
    chunk_fixed()
    chunk_recursive()
    chunk_count()
    cutoff_timeline()
    exact_code()
    pq_memory()
    toy_store_query()
    print("done")
