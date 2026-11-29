import math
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


def line(b, x1, y1, x2, y2, stroke=INK, width=1.4, dash=""):
    d = f' stroke-dasharray="{dash}"' if dash else ""
    b.parts.append(
        f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{stroke}" stroke-width="{width}"{d}/>'
    )


def dot(b, x, y, fill, r=5):
    b.parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="{fill}" stroke="#ffffff" stroke-width="1.5"/>')


def warmup_cosine(steps, peak, warmup):
    out = []
    for t in range(steps):
        if t < warmup:
            out.append(peak * (t + 1) / warmup)
        else:
            progress = min(1.0, max(0.0, (t - warmup) / (steps - warmup)))
            out.append(peak * 0.5 * (1 + math.cos(math.pi * progress)))
    return out


@board("domain-adaptation-three-ways")
def three_ways():
    b = Board(1200, 760, "Three ways to get a domain LLM", "D1 = general text, D2 = domain text; the middle path is the usual choice")
    cols = [
        (30, "grey", "1. Regular pre-training", ["random weights", "train on D1 only"], "General model", ["no domain depth"], "every foundation model"),
        (430, "green", "2. Continued pre-training", ["start from open weights (D1)", "train on D2 plus some D1"], "Domain model, low cost", ["most common choice"], "FinLLaMA: Llama 3 8B + 52B finance + 18B general"),
        (830, "orange", "3. Domain pre-training from scratch", ["random weights", "train on D1 + D2 together"], "Domain model, very expensive", ["needs a huge domain corpus"], "BloombergGPT: 50B params, 363B finance + 345B general"),
    ]
    w = 340
    tops = []
    for x, color, title, lines, out, out_lines, example in cols:
        b.group(x - 10, 95, w + 20, 395, "", color)
        start = b.card(x, 110, w, 96, title, lines, color, size=12)
        res = b.card(x, 266, w, 76, out, out_lines, color, size=12)
        ex = b.card(x, 386, w, 84, "Example", [example], "yellow" if color != "grey" else "grey", size=12, dashed=True)
        b.arrow(start.bottom(), res.top(), label="next-token loss")
        b.arrow(res.bottom(), ex.top())
        tops.append((start, res))
    b.arrow(tops[0][1].right(), tops[1][0].left(0.7), via=[(400, 304), (400, 177)], color="green")

    b.group(20, 520, 1160, 220, "Brakes on catastrophic forgetting", "red")
    b.card(40, 565, 360, 150, "Replay (data mixing)", ["mix a share of D1 into every batch", "about 5% is often enough;", "FinLLaMA used about 25%", "most effective and standard"], "red", size=12)
    b.card(420, 565, 360, 150, "Re-warm the learning rate", ["pre-training ends near 0", "raise it to the peak, then decay", "higher peak: learns faster,", "forgets more"], "purple", size=12)
    b.card(800, 565, 360, 150, "LoRA / PEFT", ["freeze the base weights,", "train small adapters", "forgets less, learns less", "best for fine-tuning"], "teal", size=12)
    return b


@board("domain-adaptation-worked-example")
def worked_example():
    b = Board(1200, 800, "FinLLaMA's mix and a re-warmed schedule, by hand", "Steps 1 to 5: the data mix. Steps 6 to 8: the learning rate, peak 3e-4")
    b.group(20, 95, 440, 685, "The data mix", "green")
    steps = [
        ("1. total", ["52B finance + 18B general = 70B"], "green"),
        ("2. ratio", ["52 / 18 = 2.89, about 3 : 1"], "green"),
        ("3. general share", ["18 / 70 = 25.7% replay"], "green"),
        ("4. check 3 : 1", ["70 / 4 = 17.5B general, close to 18B"], "yellow"),
        ("5. one batch of 128", ["128 x 0.25 = 32 general, 96 finance"], "blue"),
    ]
    y = 140
    prev = None
    for title, lines, color in steps:
        c = b.card(40, y, 400, 92, title, lines, color, size=12)
        if prev:
            b.arrow(prev.bottom(), c.top())
        prev = c
        y += 126

    b.group(490, 95, 690, 685, "The schedule: 1,000 steps, then 500 of CPT", "purple")
    px, py, pw, ph = 560, 150, 580, 250
    line(b, px, py + ph, px + pw, py + ph, FAINT)
    line(b, px, py, px, py + ph, FAINT)
    raw_text(b, px - 8, py + 5, "3e-4", 12, FAINT, "end")
    raw_text(b, px - 8, py + ph + 4, "0", 12, FAINT, "end")
    pre = warmup_cosine(1000, 3e-4, 100)
    cpt = warmup_cosine(500, 3e-4, 50)
    full = pre + cpt

    def sx(step):
        return px + pw * step / 1500

    def sy(v):
        return py + ph - ph * v / 3e-4

    pts = " ".join(f"{sx(i):.1f},{sy(v):.1f}" for i, v in enumerate(full) if i % 5 == 0 or i in (999, 1000))
    b.parts.append(f'<polyline points="{pts}" fill="none" stroke="{PALETTE["purple"]["stroke"]}" stroke-width="2.4"/>')
    line(b, sx(1000), py, sx(1000), py + ph, PALETTE["red"]["stroke"], 1.4, "5 4")
    raw_text(b, sx(500), py + ph + 22, "pre-training", 12, PALETTE["purple"]["text"])
    raw_text(b, sx(1250), py + ph + 22, "CPT (re-warmed)", 12, PALETTE["red"]["text"])
    for step, label, dx, dy, anchor in [(49, "step 49", 8, 6, "start"), (550, "step 550", 10, -8, "start"), (999, "step 999", -8, -10, "end")]:
        dot(b, sx(step), sy(full[step]), PALETTE["dark"]["stroke"])
        raw_text(b, sx(step) + dx, sy(full[step]) + dy, label, 12, INK, anchor, "700")
    raw_text(b, px + pw / 2, py + ph + 44, "step (0 to 1,499)", 12, FAINT)

    c6 = b.card(510, 470, 205, 140, "6. warm-up", ["step 49:", "3e-4 x 50 / 100", "= 1.5e-4,", "half the peak"], "purple", size=12)
    c7 = b.card(735, 470, 205, 140, "7. cosine", ["step 550:", "progress 450/900", "= 0.5, so", "3e-4 x 0.5 x 1", "= 1.5e-4"], "purple", size=12)
    c8 = b.card(960, 470, 200, 140, "8. last step", ["cos(pi) = -1,", "rate is almost 0:", "9.14e-10"], "red", size=12)
    b.card(510, 640, 650, 116, "Why CPT re-warms", ["without it, CPT would run at 9.14e-10 the whole time;", "re-warmed, it climbs back to 3.00e-04 by step 1049", "and its mean over CPT is 1.51e-04"], "red", size=12, dashed=True)
    return b


@board("recipes-pipeline")
def recipes_pipeline():
    b = Board(1200, 700, "Pre-training is a production line", "Same next-token objective everywhere; the data, the stages and the efficiency differ")
    b.group(20, 95, 1160, 175, "Earlier models build the data", "teal")
    b.card(40, 140, 360, 110, "Extract", ["Qwen2.5-VL reads PDFs,", "Qwen2.5 cleans the text"], "teal", size=12)
    b.card(420, 140, 360, 110, "Label", ["Llama 2 labels a sample;", "fastText and DistilRoBERTa", "score the whole web"], "teal", size=12)
    b.card(800, 140, 360, 110, "Write", ["Qwen2.5-Math and Qwen2.5-Coder", "write textbooks, Q&A and code"], "teal", size=12)

    y = 340
    raw = b.card(20, y, 150, 100, "Raw data", ["web, PDFs,", "code"], "grey", size=12)
    flt = b.card(210, y, 200, 100, "Filter", ["heuristics, de-dup,", "judge-model scores"], "blue", size=12)
    mix = b.card(450, y, 220, 100, "Mix and stage", ["general, reasoning,", "long context"], "blue", size=12)
    ann = b.card(710, y, 200, 100, "Anneal", ["LR to 0 on the", "best data"], "purple", size=12)
    base = b.card(950, y, 230, 100, "Base model", ["continues text"], "orange", size=12)
    b.arrow(raw.right(), flt.left())
    b.arrow(flt.right(), mix.left())
    b.arrow(mix.right(), ann.left())
    b.arrow(ann.right(), base.left())
    b.arrow((220, 250), flt.top(0.3), color="teal", label="text", label_dy=-4)
    b.arrow((480, 250), flt.top(0.75), via=[(480, 300), (360, 300)], color="teal", label="scores", label_dy=-12)
    b.arrow((980, 250), mix.top(0.86), via=[(980, 300), (639, 300)], color="teal", label="synthetic data")

    post = b.card(950, 500, 230, 80, "Post-training", ["instruct model"], "green", size=12)
    b.arrow(base.bottom(), post.top(), label="later")

    b.group(20, 480, 890, 200, "Two recipes, three stages each", "yellow")
    b.table(40, 525, [180, 330, 360], [
        ["", "Llama 3 405B", "Qwen3"],
        ["stage 1", "about 15.6T tokens, 8K context", "30T+ tokens, 4K context"],
        ["stage 2", "8K to 128K, about 800B tokens", "about 5T more, STEM and code"],
        ["stage 3", "anneal, final 40M tokens", "context to 32K"],
    ], header_color="yellow", size=12)
    b.card(950, 600, 230, 80, "Cost", ["C = 6 x N x D,", "N = active params"], "red", size=12)
    return b


@board("recipes-worked-example")
def recipes_worked():
    b = Board(1200, 780, "Compute and the metric mirage, by hand", "Left: C = 6 x N x D with active parameters. Right: exact match on a 10-token answer is p to the 10th")
    b.group(20, 95, 560, 665, "Steps 1 to 4: compute", "red")
    c1 = b.card(40, 140, 520, 110, "1. Llama 3.1 405B (dense)", ["6 x 405 = 2,430", "2,430 x 15.6 = 37,908", "C = 3.79 x 10^25 FLOPs"], "red", size=12)
    c2 = b.card(40, 290, 520, 110, "2. DeepSeek-V3 (37B active)", ["6 x 37 = 222", "222 x 14.8 = 3,285.6", "C = 3.29 x 10^24 FLOPs"], "orange", size=12)
    c3 = b.card(40, 440, 520, 90, "3. ratio", ["3.79e25 / 3.29e24 = 11.5x more for Llama"], "yellow", size=12)
    c4 = b.card(40, 570, 520, 160, "4. if all 671B were active", ["6 x 671 x 14.8 = 59,584.8", "C = 5.96 x 10^25 FLOPs", "18.1x its real cost", "use ACTIVE parameters for MoE"], "grey", size=12)
    b.arrow(c1.bottom(), c2.top())
    b.arrow(c2.bottom(), c3.top())
    b.arrow(c3.bottom(), c4.top())

    b.group(610, 95, 570, 665, "Steps 5 to 7: the mirage", "blue")
    rows = [("5.", 0.5, "0.5^10", 0.001), ("6.", 0.9, "0.9^10", 0.349), ("7.", 0.98, "0.98^10", 0.817)]
    y = 150
    raw_text(b, 640, y, "per-token p", 13, PALETTE["blue"]["text"], "start", "700")
    raw_text(b, 640, y + 20, "exact match = p^10", 13, PALETTE["orange"]["text"], "start", "700")
    y = 200
    for step, p, expr, em in rows:
        raw_text(b, 640, y + 18, f"{step} p = {p}", 13, INK, "start", "700")
        b.bar(640, y + 32, 360, p, color="blue")
        raw_text(b, 1012, y + 45, f"{p}", 12, INK, "start")
        b.bar(640, y + 62, 360, em, color="orange")
        raw_text(b, 1012, y + 75, f"{expr} = {em}", 12, INK, "start")
        y += 120
    b.card(630, 570, 530, 160, "In words", ["per-token accuracy rises steadily;", "exact match multiplies 10 chances,", "so it sits near zero and then", "shoots up: about 1 in 1,000 at", "p = 0.5, 0.817 at p = 0.98"], "blue", size=12, dashed=True)
    return b


def main(names):
    todo = names or list(BOARDS)
    for name in todo:
        key = next(k for k, v in NAMES.items() if k == name or v == name or v.endswith(name))
        path = BOARDS[key]().save(OUT / f"{NAMES[key]}.svg")
        print(path.relative_to(OUT.parents[2]))


if __name__ == "__main__":
    main(sys.argv[1:])
