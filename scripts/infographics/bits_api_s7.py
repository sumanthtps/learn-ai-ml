from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch, Rectangle

OUT = Path(__file__).resolve().parents[2] / "static/img/bits-api"
BLUE, ORANGE, GREEN, PURPLE, RED, GREY, INK = "#2a78d6", "#eb6834", "#1baf7a", "#7048e8", "#e03131", "#adb5bd", "#343a40"
plt.rcParams.update({"font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False, "font.size": 11})

X_TRAIN = np.array([0.02, 0.10, 0.18, 0.27, 0.35, 0.44, 0.52, 0.61, 0.70, 0.79, 0.88, 0.97])
NOISE = np.array([0.12, -0.18, 0.15, -0.10, 0.20, -0.14, 0.09, -0.16, 0.13, -0.08, 0.17, -0.11])
Y_TRAIN = np.sin(2 * np.pi * X_TRAIN) + NOISE
X_TEST = np.linspace(0.05, 0.95, 10)
Y_TEST = np.sin(2 * np.pi * X_TEST)


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name, dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))


def box(ax, x, y, w, h, text, color, size=10, fc=None, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04", facecolor=fc or "white", edgecolor=color, lw=2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size, color=color if fc is None else "white", weight="bold" if bold else "normal")


def arrow(ax, x0, y0, x1, y1, color=INK):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="->", color=color, lw=2))


def fits():
    xs = np.linspace(0, 1, 300)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=True)
    titles = {1: "Degree 1: too simple (high bias)", 3: "Degree 3: about right", 9: "Degree 9: memorises noise (high variance)"}
    for ax, d in zip(axes, (1, 3, 9)):
        coef = np.polyfit(X_TRAIN, Y_TRAIN, d)
        ax.plot(xs, np.sin(2 * np.pi * xs), color=GREY, lw=2, ls="--", label="true pattern")
        ax.plot(xs, np.polyval(coef, xs), color=BLUE if d != 9 else RED, lw=2.8, label="fitted model")
        ax.scatter(X_TRAIN, Y_TRAIN, color=ORANGE, zorder=5, s=36, label="training points")
        tr, te = rmse(np.polyval(coef, X_TRAIN), Y_TRAIN), rmse(np.polyval(coef, X_TEST), Y_TEST)
        ax.set_title(titles[d], fontsize=10.5, weight="bold", loc="left")
        ax.text(0.03, -1.75, f"training error {tr:.3f}\ntest error {te:.3f}", fontsize=10.5, color=INK)
        ax.set_ylim(-2.0, 1.7)
        ax.set_xlabel("input")
    axes[0].legend(loc="upper right", frameon=False, fontsize=9)
    save(fig, "s7-bias-variance-fits.png")


def error_curve():
    degs = np.arange(1, 11)
    tr, te = [], []
    for d in degs:
        coef = np.polyfit(X_TRAIN, Y_TRAIN, d)
        tr.append(rmse(np.polyval(coef, X_TRAIN), Y_TRAIN))
        te.append(rmse(np.polyval(coef, X_TEST), Y_TEST))
    fig, ax = plt.subplots(figsize=(9, 4.2))
    ax.plot(degs, tr, "o-", color=ORANGE, lw=2.5, label="training error")
    ax.plot(degs, te, "o-", color=BLUE, lw=2.5, label="test error")
    best = int(degs[int(np.argmin(te))])
    ax.axvline(best, color=GREEN, ls="--")
    ax.text(best + 0.1, max(te) * 0.85, f"best test error at degree {best}", color=GREEN, weight="bold")
    ax.annotate("high bias:\nboth errors high", (1, te[0]), xytext=(1.3, te[0] * 0.78), fontsize=10)
    ax.annotate("high variance:\ntraining low, test rising", (9, te[8]), xytext=(6.2, te[8] + 0.25), fontsize=10, arrowprops=dict(arrowstyle="->"))
    ax.set_xlabel("model complexity (polynomial degree)")
    ax.set_ylabel("error (RMSE)")
    ax.set_xticks(degs)
    ax.legend(frameon=False, loc="upper right")
    ax.set_title("Balancing bias and variance", loc="left", weight="bold")
    save(fig, "s7-bias-variance-curve.png")


def three_generations():
    fig, ax = plt.subplots(figsize=(12, 5.2))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 5.6)
    ax.axis("off")
    cols = [BLUE, ORANGE, GREEN]
    heads = ["Gen 1: basic machine learning", "Gen 2: deep learning", "Gen 3: transfer learning and transformers"]
    for i, (c, h) in enumerate(zip(cols, heads)):
        x0 = i * 4
        ax.text(x0 + 0.1, 5.25, h, color=c, weight="bold", fontsize=11)
    box(ax, 0.1, 3.3, 1.5, 1.2, "photo\nof a cat", BLUE, 9.5)
    arrow(ax, 1.65, 3.9, 2.0, 3.9, BLUE)
    box(ax, 2.0, 3.3, 1.8, 1.2, "YOU pick:\near shape, size,\nnose shape", BLUE, 9, fc=None)
    arrow(ax, 2.9, 3.25, 2.9, 2.55, BLUE)
    box(ax, 0.9, 1.35, 2.9, 1.2, "algorithm: naive Bayes,\ntree, SVM, KNN", BLUE, 9.5)
    arrow(ax, 2.35, 1.3, 2.35, 0.65, BLUE)
    ax.text(0.2, 0.25, "label: cat   (good with small, structured data)", fontsize=9.5, color=BLUE)
    box(ax, 4.1, 3.3, 1.5, 1.2, "raw pixels", ORANGE, 9.5)
    for k, (t, w) in enumerate((("edges", 1.0), ("shapes", 1.0), ("ears, eyes", 1.2))):
        xx = 5.8 + k * 0.7
    layers = ["edges and colours", "shapes and textures", "ears, eyes, face"]
    for k, t in enumerate(layers):
        box(ax, 5.8, 3.95 - k * 0.95, 1.9, 0.75, t, ORANGE, 8.5)
        if k:
            arrow(ax, 6.75, 3.95 - k * 0.95 + 0.85, 6.75, 3.95 - k * 0.95 + 0.75, ORANGE)
    arrow(ax, 5.65, 3.9, 5.8, 4.3, ORANGE)
    box(ax, 5.8, 0.55, 1.9, 0.7, "output: cat", ORANGE, 9.5)
    arrow(ax, 6.75, 1.1, 6.75, 1.25, ORANGE)
    ax.text(4.1, 0.15, "the network learns the features itself", fontsize=9.5, color=ORANGE)
    box(ax, 8.1, 3.9, 3.6, 0.9, "pre-train on millions of images", GREEN, 9.5)
    arrow(ax, 9.9, 3.85, 9.9, 3.3, GREEN)
    box(ax, 8.1, 2.4, 3.6, 0.9, "pre-trained model\n(knows edges and shapes)", GREEN, 9)
    arrow(ax, 9.9, 2.35, 9.9, 1.8, GREEN)
    box(ax, 8.1, 0.9, 3.6, 0.9, "fine-tune on a few cats and dogs", GREEN, 9.5)
    ax.text(8.1, 0.35, "less data, less training time", fontsize=9.5, color=GREEN)
    save(fig, "s7-three-generations.png")


def confusion():
    cm = np.array([[4, 2], [2, 12]])
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.8), gridspec_kw={"width_ratios": [1, 1.1]})
    a1.imshow(np.array([[0.1, 0.1], [0.1, 0.1]]), cmap="Greys", vmin=0, vmax=1)
    colors = [[GREEN, RED], [RED, GREEN]]
    labels = [["TP", "FN"], ["FP", "TN"]]
    for i in range(2):
        for j in range(2):
            a1.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, facecolor=colors[i][j], alpha=0.3, edgecolor="white", lw=3))
            a1.text(j, i - 0.12, str(cm[i, j]), ha="center", va="center", fontsize=26, weight="bold", color=INK)
            a1.text(j, i + 0.25, labels[i][j], ha="center", va="center", fontsize=11, color=INK)
    a1.set_xticks([0, 1])
    a1.set_xticklabels(["predicted spam", "predicted not spam"])
    a1.set_yticks([0, 1])
    a1.set_yticklabels(["actual spam", "actual not spam"])
    a1.set_title("Confusion matrix of 20 e-mails", loc="left", weight="bold", fontsize=11)
    for s in a1.spines.values():
        s.set_visible(False)
    names = ["accuracy", "precision", "recall", "F1"]
    vals = [0.8, 4 / 6, 4 / 6, 2 * (4 / 6) * (4 / 6) / (8 / 6)]
    a2.barh(names[::-1], vals[::-1], color=[PURPLE, ORANGE, BLUE, GREEN])
    for i, v in enumerate(vals[::-1]):
        a2.text(v + 0.02, i, f"{v:.3f}", va="center")
    a2.set_xlim(0, 1.1)
    a2.set_title("(TP+TN)/all, TP/(TP+FP), TP/(TP+FN)", loc="left", fontsize=10)
    save(fig, "s7-confusion-metrics.png")


def accuracy_trap():
    rows = [("Always 'recovered'", 0.909, 0.0), ("Logistic regression", 0.900, 0.0), ("Naive Bayes", 0.906, 0.036), ("Decision tree", 0.890, 0.036), ("KNN (k=7)", 0.890, 0.071), ("Random forest", 0.896, 0.143)]
    fig, ax = plt.subplots(figsize=(10, 4.4))
    y = np.arange(len(rows))[::-1]
    ax.barh(y + 0.18, [r[1] for r in rows], 0.34, color=BLUE, label="accuracy")
    ax.barh(y - 0.18, [r[2] for r in rows], 0.34, color=RED, label="recall for the 'expired' class")
    for yy, r in zip(y, rows):
        ax.text(r[1] + 0.01, yy + 0.18, f"{r[1]:.3f}", va="center", fontsize=9.5)
        ax.text(r[2] + 0.01, yy - 0.18, f"{r[2]:.3f}", va="center", fontsize=9.5, color=RED)
    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows])
    ax.set_xlim(0, 1.1)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=2)
    ax.set_title("Accuracy near 0.90 for every model, while almost no expired patient is found", loc="left", weight="bold", fontsize=11)
    save(fig, "s7-accuracy-trap.png")


def semma_flow():
    fig, ax = plt.subplots(figsize=(12.5, 4.4))
    ax.set_xlim(0, 25)
    ax.set_ylim(0, 8.5)
    ax.axis("off")
    steps = [
        ("Sample", "1,233 patients\n110 expired (8.9%)\ntrain 924, test 309", BLUE),
        ("Explore", "25 null ages\nseverity vs outcome\nchi-square 43.3", ORANGE),
        ("Modify", "fill age with\nmedian 54\nstandardise", GREEN),
        ("Model", "logistic, Bayes, tree,\nKNN, forest", PURPLE),
        ("Assess", "accuracy 0.89 to 0.91\nrecall 0.00 to 0.14", RED),
    ]
    for i, (t, body, c) in enumerate(steps):
        x = 0.3 + i * 5
        box(ax, x, 5.4, 4.2, 1.9, t, c, 14, fc=c, bold=True)
        box(ax, x, 1.2, 4.2, 3.6, body, c, 10.5)
        if i < 4:
            arrow(ax, x + 4.25, 6.35, x + 5.0, 6.35, INK)
    ax.text(0.3, 0.3, "The class's case study used 1,233 patients too. These numbers come from the seeded stand-in data in this chapter's code.", fontsize=10, color=INK)
    save(fig, "s7-semma-flow.png")


def transfer_result():
    per = [1, 2, 5, 20]
    raw = [0.734, 0.855, 0.910, 0.952]
    frozen = [0.594, 0.693, 0.787, 0.894]
    x = np.arange(4)
    fig, ax = plt.subplots(figsize=(9, 4.2))
    ax.bar(x - 0.2, raw, 0.4, color=BLUE, label="new classifier on raw pixels")
    ax.bar(x + 0.2, frozen, 0.4, color=ORANGE, label="frozen base from task 1 + new head")
    for i in range(4):
        ax.text(x[i] - 0.2, raw[i] + 0.01, f"{raw[i]:.3f}", ha="center", fontsize=9.5)
        ax.text(x[i] + 0.2, frozen[i] + 0.01, f"{frozen[i]:.3f}", ha="center", fontsize=9.5)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{p} labelled\nper class" for p in per])
    ax.set_ylim(0.4, 1.05)
    ax.set_ylabel("accuracy on digits 5 to 9")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, fontsize=9.5)
    ax.set_title("Transfer did not help here: the borrowed features only knew digits 0 to 4", loc="left", weight="bold", fontsize=11)
    save(fig, "s7-transfer-result.png")


def mlflow_registry():
    fig, ax = plt.subplots(figsize=(11, 4.4))
    ax.set_xlim(0, 22)
    ax.set_ylim(0, 8.6)
    ax.axis("off")
    runs = [("Version 1", "rf-depth-2", "RMSE 61.033", BLUE), ("Version 2", "rf-depth-4", "RMSE 60.783  (best)", GREEN), ("Version 3", "rf-depth-8", "RMSE 61.900", ORANGE)]
    for i, (v, r, m, c) in enumerate(runs):
        x = 0.4 + i * 7.2
        box(ax, x, 2.7, 6.3, 3.4, "", c)
        ax.text(x + 3.15, 5.25, v, ha="center", weight="bold", color=c, fontsize=13)
        ax.text(x + 3.15, 4.2, f"from run {r}", ha="center", fontsize=10.5)
        ax.text(x + 3.15, 3.4, m, ha="center", fontsize=10.5, weight="bold")
    ax.text(0.4, 7.9, "Registered model: diabetes-rf", weight="bold", fontsize=12)
    arrow(ax, 17.6, 1.4, 17.6, 2.65, RED)
    ax.text(17.6, 0.8, "alias 'production' moved to v3 ...", ha="center", fontsize=10, color=RED)
    arrow(ax, 10.6, 1.4, 10.6, 2.65, GREEN)
    ax.text(10.6, 0.8, "... then rolled back to v2", ha="center", fontsize=10, color=GREEN, weight="bold")
    save(fig, "s7-mlflow-registry.png")


def errors():
    actual = np.array([200, 250, 300, 350, 400])
    pred = np.array([210, 240, 330, 340, 380])
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot([180, 420], [180, 420], color=GREY, ls="--", label="perfect prediction")
    ax.scatter(actual, pred, color=BLUE, s=60, zorder=4, label="model")
    for a, p in zip(actual, pred):
        ax.plot([a, a], [a, p], color=RED, lw=2)
        ax.text(a + 4, (a + p) / 2, f"{p - a:+d}", color=RED, fontsize=10)
    ax.set_xlabel("actual price (thousand)")
    ax.set_ylabel("predicted price (thousand)")
    ax.set_title("Errors +10, -10, +30, -10, -20: MAE 16, RMSE 17.89, R-squared 0.936", loc="left", weight="bold", fontsize=11)
    ax.legend(frameon=False, loc="upper left")
    save(fig, "s7-regression-errors.png")


def trad_vs_ml():
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.set_xlim(0, 22)
    ax.set_ylim(0, 8)
    ax.axis("off")
    ax.text(0.3, 7.4, "Traditional programming", weight="bold", color=BLUE, fontsize=12)
    box(ax, 0.3, 4.6, 4.2, 1.8, "data", BLUE)
    box(ax, 5.2, 4.6, 5.2, 1.8, "rules written by hand\nif 'lottery' in text ...", BLUE, 9.5)
    box(ax, 11.4, 4.6, 3.4, 1.8, "output", BLUE)
    arrow(ax, 4.55, 5.5, 5.15, 5.5, BLUE)
    arrow(ax, 10.45, 5.5, 11.35, 5.5, BLUE)
    ax.text(0.3, 3.4, "Machine learning", weight="bold", color=ORANGE, fontsize=12)
    box(ax, 0.3, 0.8, 4.2, 1.8, "thousands of\nlabelled e-mails", ORANGE, 9.5)
    box(ax, 5.2, 0.8, 5.2, 1.8, "learning algorithm", ORANGE, 10)
    box(ax, 11.4, 0.8, 3.4, 1.8, "trained model", ORANGE, 10, fc=ORANGE, bold=True)
    arrow(ax, 4.55, 1.7, 5.15, 1.7, ORANGE)
    arrow(ax, 10.45, 1.7, 11.35, 1.7, ORANGE)
    box(ax, 15.8, 0.8, 5.9, 1.8, "new data -> prediction\nspam, 98%", ORANGE, 10)
    arrow(ax, 14.85, 1.7, 15.75, 1.7, ORANGE)
    save(fig, "s7-traditional-vs-ml.png")


if __name__ == "__main__":
    fits()
    error_curve()
    three_generations()
    confusion()
    accuracy_trap()
    semma_flow()
    transfer_result()
    mlflow_registry()
    errors()
    trad_vs_ml()
    print("done")
