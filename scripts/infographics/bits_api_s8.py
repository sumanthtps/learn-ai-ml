from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch

OUT = Path(__file__).resolve().parents[2] / "static/img/bits-api"
BLUE, ORANGE, GREEN, PURPLE, RED, GREY, INK = "#2a78d6", "#eb6834", "#1baf7a", "#7048e8", "#e03131", "#adb5bd", "#343a40"
plt.rcParams.update({"font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False, "font.size": 11})


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name, dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def box(ax, x, y, w, h, text, color, size=10, filled=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04", facecolor=color if filled else "white", edgecolor=color, lw=2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size, color="white" if filled else color, weight="bold")


def arrow(ax, x0, y0, x1, y1, color=INK):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="->", color=color, lw=2))


def asr_signal():
    rate = 8000
    t = np.arange(0, 1.0, 1 / rate)
    signal = np.where(t < 0.5, np.sin(2 * np.pi * 440 * t), np.sin(2 * np.pi * 880 * t))
    signal = signal + 0.1 * np.random.default_rng(0).standard_normal(len(t))
    frame, hop = 400, 200
    window = np.hanning(frame)
    frames = np.stack([signal[i:i + frame] * window for i in range(0, len(signal) - frame, hop)])
    spec = np.abs(np.fft.rfft(frames, axis=1))
    freqs = np.fft.rfftfreq(frame, 1 / rate)
    return t, signal, spec, freqs, hop / rate


def spectrogram():
    t, signal, spec, freqs, step = asr_signal()
    fig, (a, b) = plt.subplots(2, 1, figsize=(8, 6.2), gridspec_kw={"height_ratios": [1, 1.6]})
    a.plot(t[:600], signal[:600], color=BLUE, lw=1)
    a.plot(t[3800:4400] - t[3800] + t[0], signal[3800:4400], color=ORANGE, lw=1, alpha=0)
    a.set_title("1. Capture: a waveform (first 75 ms shown, 440 Hz tone plus noise)", fontsize=11, loc="left")
    a.set_xlabel("time (s)")
    a.set_ylabel("amplitude")
    b.imshow(spec.T[:60], origin="lower", aspect="auto", cmap="magma", extent=[0, spec.shape[0] * step, 0, freqs[59]])
    b.set_title("2. Feature extraction: frequency strength in each 50 ms frame", fontsize=11, loc="left")
    b.set_xlabel("time (s)")
    b.set_ylabel("frequency (Hz)")
    b.axhline(440, color="white", lw=0.6, ls=":")
    b.axhline(880, color="white", lw=0.6, ls=":")
    b.text(0.02, 470, "440 Hz", color="white", fontsize=9)
    b.text(0.52, 910, "880 Hz", color="white", fontsize=9)
    fig.tight_layout()
    save(fig, "s8-asr-spectrogram.png")


def size_speed():
    fig, (a, b) = plt.subplots(1, 2, figsize=(8, 3.6))
    names = ["DistilBERT", "BERT base"]
    for ax, vals, title, unit in [(a, [66.4, 109.5], "Parameters", "millions"), (b, [22.3, 43.8], "Time for a batch of 16", "milliseconds")]:
        bars = ax.bar(names, vals, color=[GREEN, BLUE], width=0.55)
        ax.set_title(title, fontsize=11)
        ax.set_ylabel(unit)
        for r, v in zip(bars, vals):
            ax.text(r.get_x() + r.get_width() / 2, v, f"{v}", ha="center", va="bottom", fontsize=11, weight="bold")
        ax.set_ylim(0, max(vals) * 1.2)
    fig.tight_layout()
    save(fig, "s8-distilbert-vs-bert.png")


def sentiment_scores():
    fig, ax = plt.subplots(figsize=(8, 3.2))
    texts = ["I love this movie!", "Worst experience ever.", "The film was fine, nothing special."]
    probs = [0.9999, 0.9998, 0.5937]
    labels = ["POSITIVE", "NEGATIVE", "POSITIVE"]
    cols = [GREEN, RED, ORANGE]
    y = np.arange(3)[::-1]
    ax.barh(y, probs, color=cols, height=0.5)
    ax.set_yticks(y, texts)
    ax.set_xlim(0, 1.5)
    ax.axvline(0.5, color=GREY, ls="--", lw=1)
    for yi, p, l in zip(y, probs, labels):
        ax.text(p + 0.01, yi, f"{l}  {p:.4f}", va="center", fontsize=10, weight="bold")
    ax.set_xlabel("confidence of the label shown")
    fig.tight_layout()
    save(fig, "s8-sentiment-confidence.png")


def ner_highlight():
    fig, ax = plt.subplots(figsize=(9.5, 2.6))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 30)
    ax.axis("off")
    parts = [("Ankita Karmakar", "PERSON", BLUE, 18), (" teaches at ", None, None, 11), ("BITS", "ORG", ORANGE, 5), (" ", None, None, 1), ("Pilani", "PLACE", GREEN, 7), (" in ", None, None, 3), ("Rajasthan", "PLACE", GREEN, 10)]
    x = 2
    for text, tag, col, w in parts:
        if tag:
            ax.add_patch(FancyBboxPatch((x, 12), w + 3, 8, boxstyle="round,pad=0.3", facecolor=col, alpha=0.18, edgecolor=col, lw=2))
            ax.text(x + (w + 3) / 2, 16, text.strip(), ha="center", va="center", fontsize=11, weight="bold", color=INK)
            ax.text(x + (w + 3) / 2, 7, tag, ha="center", fontsize=9, color=col, weight="bold")
            x += w + 5
        else:
            ax.text(x, 16, text, ha="left", va="center", fontsize=11, color=INK)
            x += w * 1.15
    ax.text(2, 27, "Named entity recognition labels words inside the text, not the whole text", fontsize=11, color=INK, weight="bold")
    save(fig, "s8-ner-highlight.png")


def model_selection():
    fig, ax = plt.subplots(figsize=(8.5, 7))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 14)
    ax.axis("off")
    steps = [("1  Kind of problem", "general purpose or specific", BLUE), ("2  Task", "NLP, vision or speech", BLUE), ("3  Sub-task", "translation, QA, detection ...", BLUE), ("4  Model size", "large = capable but heavy, small = fast and cheap", ORANGE), ("5  Metrics", "accuracy, F1, precision, recall", ORANGE), ("6  Test on your data", "compare accuracy, speed, memory, cost", GREEN)]
    for i, (a, b, c) in enumerate(steps):
        y = 12 - i * 2.2
        box(ax, 0.6, y, 3.4, 1.5, a, c, size=11, filled=True)
        ax.text(4.3, y + 0.75, b, va="center", fontsize=11, color=INK)
        if i < 5:
            arrow(ax, 2.3, y - 0.05, 2.3, y - 0.65)
    ax.text(0.6, 0.2, "The best model is the one that meets your requirements, not the largest one.", fontsize=10.5, color=INK, style="italic")
    save(fig, "s8-model-selection.png")


def sophia_flow():
    fig, ax = plt.subplots(figsize=(13, 4.6))
    ax.set_xlim(0, 20)
    ax.set_ylim(0, 8)
    ax.axis("off")
    items = [("Child asks\nfor a story", INK), ("Microphone", PURPLE), ("ASR\nspeech\nto text", BLUE), ("NLU\nfinds the\nintent", BLUE), ("Language\nmodel writes\nthe story", ORANGE), ("Text to\nspeech", GREEN), ("Robot\nspeaks", INK)]
    for i, (t, c) in enumerate(items):
        x = 0.2 + i * 2.85
        box(ax, x, 3.2, 2.3, 2.2, t, c, size=9, filled=c != INK)
        if i < 6:
            arrow(ax, x + 2.35, 4.3, x + 2.85, 4.3)
    box(ax, 1.0, 0.3, 7.6, 1.5, "Camera + computer vision:\nface tracking and recognition", RED, size=9)
    box(ax, 11.4, 0.3, 7.6, 1.5, "Actuators:\nfacial expression and gestures", RED, size=9)
    arrow(ax, 1.4, 1.85, 1.4, 3.15, RED)
    arrow(ax, 17.2, 1.85, 17.2, 3.15, RED)
    save(fig, "s8-sophia-flow.png")


def task_model_dataset():
    fig, ax = plt.subplots(figsize=(11, 3.6))
    ax.set_xlim(0, 18)
    ax.set_ylim(0, 7)
    ax.axis("off")
    box(ax, 0.3, 2.3, 4.6, 2.4, "TASK\nwhat to achieve\n(sentiment analysis)", BLUE, size=10, filled=True)
    box(ax, 6.9, 2.3, 4.2, 2.4, "MODEL\nwhich algorithm\n(fine-tuned DistilBERT)", ORANGE, size=10, filled=True)
    box(ax, 13.3, 2.3, 4.4, 2.4, "DATASET\ndata to learn or test\n(IMDB reviews)", GREEN, size=10, filled=True)
    arrow(ax, 5.0, 3.5, 6.8, 3.5)
    arrow(ax, 13.2, 3.5, 11.2, 3.5)
    ax.text(5.8, 4.4, "needs", ha="center", fontsize=9, color=INK)
    ax.text(12.2, 4.4, "learns from", ha="center", fontsize=9, color=INK)
    save(fig, "s8-task-model-dataset.png")


if __name__ == "__main__":
    spectrogram()
    size_speed()
    sentiment_scores()
    ner_highlight()
    model_selection()
    sophia_flow()
    task_model_dataset()
