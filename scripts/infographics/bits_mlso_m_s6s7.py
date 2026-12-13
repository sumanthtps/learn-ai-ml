import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch, Rectangle

OUT = Path(__file__).resolve().parents[2] / "static" / "img" / "bits-mlso-m"
BLUE, ORANGE, GREEN, RED, GREY, INK = "#2a78d6", "#eb6834", "#1baf7a", "#d9402e", "#b8bec6", "#1f2a44"
plt.rcParams.update({"font.size": 12, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 130, "savefig.bbox": "tight", "savefig.pad_inches": 0.15})


def save(fig, name):
    fig.savefig(OUT / name, facecolor="white")
    plt.close(fig)
    print("wrote", name)


def pairs_growth():
    fig, axs = plt.subplots(1, 4, figsize=(14.5, 4.2), gridspec_kw={"width_ratios": [1, 1, 1, 1.5], "wspace": 0.45})
    for ax, n in zip(axs[:3], (4, 6, 8)):
        ang = np.linspace(0, 2 * np.pi, n, endpoint=False) + np.pi / 2
        pts = np.c_[np.cos(ang), np.sin(ang)]
        for i in range(n):
            for j in range(i + 1, n):
                ax.plot(*zip(pts[i], pts[j]), color=RED, lw=1, alpha=0.7)
        ax.scatter(pts[:, 0], pts[:, 1], s=140, color=INK, zorder=3)
        ax.set_title("%d customers\n%d comparisons" % (n, n * (n - 1) // 2))
        ax.set_aspect("equal")
        ax.axis("off")
    ax = axs[3]
    ns = np.array([1e3, 1e4, 1e5])
    ax.bar(["10^3", "10^4", "10^5"], [n * n for n in ns], color=[BLUE, ORANGE, RED])
    ax.set_yscale("log")
    for k, n in enumerate(ns):
        ax.text(k, n * n * 1.6, "%d comparisons" % 0 if False else "10^%d" % int(2 * math.log10(n)), ha="center", fontweight="bold")
    ax.set_ylim(1e5, 1e12)
    ax.set_ylabel("comparisons")
    ax.set_xlabel("customers")
    ax.set_title("10 times the customers,\n100 times the comparisons")
    fig.suptitle("Compare every item with every other: the work is the square of the data", y=1.12, fontweight="bold")
    save(fig, "s6-pairs-grid-growth.png")


def circles_lift():
    rng = np.random.default_rng(1)
    t = rng.uniform(0, 2 * np.pi, 40)
    r_in = rng.uniform(0.2, 0.8, 40)
    r_out = rng.uniform(1.5, 2.2, 40)
    inner = np.c_[r_in * np.cos(t), r_in * np.sin(t)]
    outer = np.c_[r_out * np.cos(t + 1), r_out * np.sin(t + 1)]
    fig = plt.figure(figsize=(12, 4.8))
    a = fig.add_subplot(1, 2, 1)
    a.scatter(*inner.T, color=ORANGE, s=60, label="circles")
    a.scatter(*outer.T, color=BLUE, marker="*", s=110, label="stars")
    a.set_aspect("equal")
    a.set_title("In 2-D no straight line separates them")
    a.set_xlabel("u1")
    a.set_ylabel("u2")
    a.legend(loc="upper right")
    b = fig.add_subplot(1, 2, 2, projection="3d")
    z_in = (inner ** 2).sum(1)
    z_out = (outer ** 2).sum(1)
    b.scatter(inner[:, 0], inner[:, 1], z_in, color=ORANGE, s=45)
    b.scatter(outer[:, 0], outer[:, 1], z_out, color=BLUE, marker="*", s=80)
    gx, gy = np.meshgrid(np.linspace(-2.4, 2.4, 2), np.linspace(-2.4, 2.4, 2))
    b.plot_surface(gx, gy, np.full_like(gx, 1.2), alpha=0.25, color=GREEN)
    b.set_xlabel("u1")
    b.set_ylabel("u2")
    b.set_zlabel("u3 = u1² + u2²")
    b.set_title("Square the data: the marbles rise, a plane separates")
    b.view_init(22, -60)
    save(fig, "s6-circles-lifted-3d.png")


def kernel_tiles():
    rng = np.random.default_rng(3)
    centres = np.array([[0, 0], [4, 0], [0, 4], [4, 4]])
    pts = np.vstack([c + rng.normal(0, 0.9, (10, 2)) for c in centres])
    d2 = ((pts[:, None, :] - pts[None, :, :]) ** 2).sum(-1)
    k = np.exp(-0.5 * d2)
    n = len(pts)
    fig, axs = plt.subplots(1, 2, figsize=(12, 5.2))
    axs[0].imshow(k, cmap="Blues", vmin=0, vmax=1)
    for e in (10, 20, 30):
        axs[0].axhline(e - 0.5, color=INK, lw=1.2)
        axs[0].axvline(e - 0.5, color=INK, lw=1.2)
    axs[0].set_title("Kernel matrix of 40 points: dark = similar")
    axs[0].set_xlabel("sample j")
    axs[0].set_ylabel("sample i")
    owners = [["P1", "P1", "P2", "P2"], ["", "P3", "P3", "P4"], ["", "", "P4", "P1"], ["", "", "", "P2"]]
    cols = {"P1": BLUE, "P2": GREEN, "P3": ORANGE, "P4": RED, "": "#e6e8ec"}
    for i in range(4):
        for j in range(4):
            o = owners[i][j]
            axs[1].add_patch(Rectangle((j, 3 - i), 0.96, 0.96, color=cols[o]))
            axs[1].text(j + 0.48, 3 - i + 0.48, o or "mirror", ha="center", va="center", color="white" if o else "#7a828f", fontweight="bold")
    axs[1].set_xlim(0, 4)
    axs[1].set_ylim(0, 4)
    axs[1].axis("off")
    axs[1].set_title("10 of 16 tiles are computed; the rest mirror them")
    save(fig, "s6-kernel-heatmap-tiles.png")


def lru_strip():
    frames = [("hold rows 1, 3, 5", [1, 3, 5], None), ("SMO needs row 8: miss", [1, 3, 5], 8), ("evict least recently used (5), keep 1, 3, 8", [1, 3, 8], None)]
    fig, axs = plt.subplots(3, 1, figsize=(9, 5.2))
    for ax, (title, rows, want) in zip(axs, frames):
        for i, r in enumerate(rows):
            col = RED if (want and r == 5) else BLUE
            ax.add_patch(Rectangle((i * 1.2, 0), 1.0, 0.8, color=col))
            ax.text(i * 1.2 + 0.5, 0.4, "row %d" % r, ha="center", va="center", color="white", fontweight="bold")
        if want:
            ax.add_patch(Rectangle((4.4, 0), 1.0, 0.8, color=GREEN))
            ax.text(4.9, 0.4, "row %d" % want, ha="center", va="center", color="white", fontweight="bold")
            ax.annotate("", xy=(3.6, 0.4), xytext=(4.35, 0.4), arrowprops=dict(arrowstyle="->", color=INK))
        ax.set_xlim(-0.2, 6)
        ax.set_ylim(-0.1, 1)
        ax.axis("off")
        ax.set_title(title, loc="left", fontsize=12)
    fig.suptitle("Cache of three rows: a miss evicts the row used longest ago", fontweight="bold")
    save(fig, "s6-lru-strip.png")


def gd_bowl():
    h = np.diag([1.0, 10.0])
    g = lambda th: h @ th
    xs = np.linspace(-1.3, 1.3, 200)
    ys = np.linspace(-0.45, 0.45, 200)
    X, Y = np.meshgrid(xs, ys)
    J = 0.5 * (X ** 2 + 10 * Y ** 2)
    fig, axs = plt.subplots(1, 4, figsize=(15, 3.9), sharey=True)
    for ax, eta, title, steps in zip(axs, (0.02, 0.15, 0.19, 0.21), ("η = 0.02 too small: crawls along the flat direction", "η = 0.15 good", "η = 0.19 just below 2/L: zig-zags, still converges", "η = 0.21 above 2/L = 0.2: diverges"), (25, 25, 25, 7)):
        ax.contour(X, Y, J, levels=12, colors=GREY)
        th = np.array([1.2, 0.35])
        path = [th.copy()]
        for _ in range(steps):
            th = th - eta * g(th)
            path.append(th.copy())
        p = np.array(path)
        ax.plot(p[:, 0], p[:, 1], "-o", color=ORANGE if eta < 0.2 else RED, ms=3.5, lw=1.4)
        ax.plot(0, 0, "*", color=GREEN, ms=15)
        ax.set_xlim(-1.3, 1.3)
        ax.set_ylim(-0.45, 0.45)
        ax.set_title(title, fontsize=10)
    fig.suptitle("Same bowl (steepest curvature L = 10, shallowest 1), four learning rates", y=1.04, fontweight="bold")
    save(fig, "s6-gd-bowl-paths.png")


def minibatch_scatter():
    rng = np.random.default_rng(5)
    g = np.array([1.0, 0.6])
    sigma = 3.0
    fig, axs = plt.subplots(1, 3, figsize=(13, 4.4), sharex=True, sharey=True)
    for ax, b in zip(axs, (1, 32, 1024)):
        est = g + rng.normal(0, sigma / math.sqrt(b), (150, 2))
        ax.scatter(*est.T, s=14, color=BLUE, alpha=0.6)
        ax.scatter(*g, marker="*", s=240, color=RED, zorder=3)
        ax.set_title("batch %d: spread ≈ σ/√B = %.2f" % (b, sigma / math.sqrt(b)))
        ax.set_xlim(-6, 8)
        ax.set_ylim(-6, 8)
        ax.set_aspect("equal")
    fig.suptitle("150 gradient estimates from random batches (red star = the true full gradient): unbiased, but noisy", y=1.02, fontweight="bold")
    save(fig, "s6-minibatch-scatter.png")


def poly_kernel():
    fig, ax = plt.subplots(figsize=(12.5, 5.2))
    ax.axis("off")
    ax.set_xlim(0, 12.5)
    ax.set_ylim(0, 5.2)
    ax.text(0.2, 4.9, "A = (2, 3)   B = (4, 5)", fontsize=15, fontweight="bold")
    ax.add_patch(Rectangle((0.2, 2.1), 5.9, 2.4, color="#fdeee8"))
    ax.text(0.4, 4.2, "Lift to 6 dimensions, then multiply", fontweight="bold", color=ORANGE)
    ax.text(0.4, 3.55, "φ(A) = (1, 2.83, 4.24, 4, 8.49, 9)", family="monospace")
    ax.text(0.4, 3.05, "φ(B) = (1, 5.66, 7.07, 16, 28.28, 25)", family="monospace")
    ax.text(0.4, 2.4, "φ(A)·φ(B) = 1 + 16 + 30 + 64 + 240 + 225 = 576", family="monospace", fontweight="bold")
    ax.text(0.4, 1.7, "about 13 operations, and it grows with the features", color=RED)
    ax.add_patch(Rectangle((6.5, 2.1), 5.8, 2.4, color="#e7f6f0"))
    ax.text(6.7, 4.2, "Kernel trick: stay in 2 dimensions", fontweight="bold", color=GREEN)
    ax.text(6.7, 3.55, "A·B = 2×4 + 3×5 = 23", family="monospace")
    ax.text(6.7, 3.05, "(A·B + 1)² = 24² = 576", family="monospace", fontweight="bold")
    ax.text(6.7, 2.4, "same number, one dot product and a square", family="monospace")
    ax.text(6.7, 1.7, "never builds the 6-D points", color=GREEN)
    ax.text(6.28, 3.55, "=", ha="center", fontsize=18)
    ax.text(0.2, 0.8, "with 500 features the lift explodes; the kernel still costs one dot product and a square", fontsize=12)
    save(fig, "s7-polynomial-kernel-example.png")


def versions_timeline():
    fig, ax = plt.subplots(figsize=(12.5, 4.3))
    names = ["you", "Asha", "Ben", "Chen", "Divya"]
    ax.set_xlim(0, 12)
    ax.set_ylim(-0.7, len(names) + 0.4)
    for i, nme in enumerate(names):
        y = len(names) - 1 - i
        ax.text(-0.2, y, nme, ha="right", va="center", fontweight="bold")
        if i == 0:
            ax.add_patch(Rectangle((0.5, y - 0.3), 10.5, 0.6, color=RED, alpha=0.85))
            ax.text(5.7, y, "downloaded version 1, editing for 10 minutes", ha="center", va="center", color="white")
        else:
            for k in range(4):
                ax.add_patch(Rectangle((0.5 + k * 2.7 + 0.05 * i, y - 0.3), 2.5, 0.6, color=BLUE, alpha=0.8))
                ax.text(0.5 + k * 2.7 + 1.3 + 0.05 * i, y, "saves v%d" % (k + 2), ha="center", va="center", color="white", fontsize=10)
    ax.axvline(11.3, color=INK, ls="--")
    ax.text(11.4, 3.2, "you upload:\nthe shared file is\nalready v5", fontsize=10.5)
    ax.set_title("Staleness: you worked on version 1 while four colleagues moved it to version 5", fontweight="bold")
    ax.axis("off")
    save(fig, "s7-shared-document-staleness.png")


def kmeans_frames():
    rng = np.random.default_rng(11)
    centres = np.array([[2, 2], [7, 2], [12, 3], [3, 7], [8, 8], [13, 8], [2, 12], [9, 13]])
    pts = np.vstack([c + rng.normal(0, 0.9, (45, 2)) for c in centres])
    cent = pts[rng.choice(len(pts), 8, replace=False)].copy()
    fig, axs = plt.subplots(1, 3, figsize=(15, 5), sharex=True, sharey=True)
    cols = [BLUE, ORANGE, GREEN, RED, "#4a3aa7", "#eda100", "#0e8aa8", "#7a8a2a"]
    shots = {0: "start: 8 hubs placed at random", 1: "after 2 rounds", 7: "after 8 rounds: hubs have settled"}
    k = 0
    for it in range(8):
        d = np.linalg.norm(pts[:, None] - cent[None], axis=2)
        lab = d.argmin(1)
        if it in shots:
            ax = axs[list(shots).index(it)]
            for j in range(8):
                ax.scatter(*pts[lab == j].T, s=8, color=cols[j], alpha=0.7)
            ax.scatter(*cent.T, marker="s", s=110, color="white", edgecolor=INK, linewidth=2, zorder=3)
            ax.set_title(shots[it], fontsize=11)
        cent = np.array([pts[lab == j].mean(0) if (lab == j).any() else cent[j] for j in range(8)])
    fig.suptitle("Delivery hubs: every customer joins the nearest hub, then each hub moves to the middle of its customers", y=1.02, fontweight="bold")
    save(fig, "s7-delivery-hubs-frames.png")


def elkan_triangle():
    fig, ax = plt.subplots(figsize=(12.5, 4.4))
    ax.set_xlim(-6.5, 11.5)
    ax.set_ylim(-6.4, 6.6)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.add_patch(Circle((0, 0), 5, fill=False, ls="--", color=GREEN, lw=2))
    ax.text(0, 5.5, "safety radius 5 km = half of the 10 km between hubs", ha="center", color=GREEN)
    ax.plot([0, 10], [0, 0], color=GREY, lw=2)
    ax.scatter([0, 10], [0, 0], s=260, marker="s", color=INK, zorder=3)
    ax.text(0, -0.9, "hub B", ha="center", fontweight="bold")
    ax.text(10, -0.9, "hub C", ha="center", fontweight="bold")
    ax.scatter([3], [0], s=170, color=ORANGE, zorder=4)
    ax.text(3, 0.7, "your house\n3 km from B", ha="center")
    ax.annotate("", xy=(10, -2.0), xytext=(3, -2.0), arrowprops=dict(arrowstyle="<->", color=RED, lw=2))
    ax.text(7.5, -4.2, "at least 10 - 3 = 7 km to C, so C cannot be closer.\nNo need to compute the exact distance.", ha="center", color=RED)
    ax.annotate("", xy=(3, 2.2), xytext=(0, 2.2), arrowprops=dict(arrowstyle="<->", color=BLUE, lw=2))
    ax.text(1.5, 2.55, "3 km", ha="center", color=BLUE)
    ax.set_title("Elkan's triangle inequality: skip the far hub", fontweight="bold", pad=18)
    save(fig, "s7-elkan-triangle.png")


def hartigan_line():
    fig, ax = plt.subplots(figsize=(12.5, 3.9))
    ax.set_xlim(-1, 10)
    ax.set_ylim(-1.8, 2.2)
    ax.axis("off")
    ax.plot([-0.5, 9.5], [0, 0], color=GREY, lw=2)
    for x in range(0, 10):
        ax.text(x, -0.35, str(x), ha="center", fontsize=10)
    a = [0, 4]
    b = [5, 6, 7, 8, 9]
    ax.scatter(a, [0, 0], s=150, color=BLUE, zorder=3)
    ax.scatter(b, [0] * 5, s=150, color=ORANGE, zorder=3)
    ax.scatter([2], [0.9], marker="v", s=200, color=BLUE)
    ax.scatter([7], [0.9], marker="v", s=200, color=ORANGE)
    ax.text(2, 1.25, "μA = 2", ha="center", color=BLUE, fontweight="bold")
    ax.text(7, 1.25, "μB = 7", ha="center", color=ORANGE, fontweight="bold")
    ax.annotate("", xy=(6.9, 0.35), xytext=(4.1, 0.35), arrowprops=dict(arrowstyle="->", color=INK, lw=2, connectionstyle="arc3,rad=-0.4"))
    ax.text(4, -1.1, "Lloyd keeps point 4 in A (distance 2 to μA, 3 to μB).", fontsize=11)
    ax.text(4, -1.55, "Hartigan-Wong: ΔJ = (5/6)·3² - (2/1)·2² = 7.5 - 8 = -0.5, so moving it lowers the error.", fontsize=11, color=RED)
    save(fig, "s7-hartigan-wong-line.png")


def row_major():
    fig, ax = plt.subplots(figsize=(12.5, 3.8))
    ax.set_xlim(0, 12.5)
    ax.set_ylim(0, 3.8)
    ax.axis("off")
    vals = [1, 2, 3, 4, 5, 6]
    ax.text(0.2, 3.4, "Data: 3 customers, 2 features each", fontweight="bold")
    for i, (r, cname) in enumerate([(0, "customer 1"), (1, "customer 2"), (2, "customer 3")]):
        ax.text(0.2, 2.9 - i * 0.45, cname, fontsize=10)
        for f in range(2):
            ax.add_patch(Rectangle((1.9 + f * 0.7, 2.75 - i * 0.45), 0.65, 0.38, color=[BLUE, ORANGE][f], alpha=0.85))
            ax.text(2.22 + f * 0.7, 2.94 - i * 0.45, str(vals[r * 2 + f]), ha="center", va="center", color="white", fontweight="bold")
    for i, v in enumerate(vals):
        ax.add_patch(Rectangle((4.3 + i * 1.3, 1.5), 1.25, 0.8, color=[BLUE, ORANGE][i % 2], alpha=0.85))
        ax.text(4.3 + i * 1.3 + 0.62, 1.9, str(v), ha="center", va="center", color="white", fontsize=14, fontweight="bold")
        ax.text(4.3 + i * 1.3 + 0.62, 1.2, "offset %d B" % (i * 4), ha="center", fontsize=9.5)
    ax.annotate("", xy=(4.2, 2.0), xytext=(3.5, 2.0), arrowprops=dict(arrowstyle="->", color=INK))
    ax.add_patch(Rectangle((4.25, 0.55), 7.9, 0.5, fill=False, edgecolor=GREEN, lw=2.5))
    ax.text(8.2, 0.8, "one cache line is fetched together: neighbours come for free", ha="center", color=GREEN)
    ax.text(0.2, 0.3, "Row-major: all features of customer 1, then all features of customer 2, and so on.", fontsize=11)
    save(fig, "s7-row-major-memory.png")


def standardise():
    rng = np.random.default_rng(2)
    age = np.r_[rng.normal(28, 4, 60), rng.normal(62, 5, 60)]
    inc = np.r_[rng.normal(250000, 50000, 60), rng.normal(900000, 60000, 60)]
    inc[:60] += 650000 * (np.arange(60) % 2)
    za = (age - age.mean()) / age.std()
    zi = (inc - inc.mean()) / inc.std()
    fig, axs = plt.subplots(1, 2, figsize=(12.5, 4.6))
    axs[0].scatter(age, inc, s=16, color=BLUE)
    axs[0].set_xlabel("age (10 to 90 years)")
    axs[0].set_ylabel("annual income (10,000 to 1,000,000)")
    axs[0].set_xlim(0, 100)
    axs[0].set_title("Raw: income's big numbers decide every distance")
    axs[1].scatter(za, zi, s=16, color=ORANGE)
    axs[1].set_xlabel("age, z-score")
    axs[1].set_ylabel("income, z-score")
    axs[1].set_title("Standardised: both features count equally")
    save(fig, "s7-standardise-age-income.png")


def minibatch_comm():
    fig, axs = plt.subplots(1, 2, figsize=(12.5, 4.4))
    bs = [1, 10, 100]
    axs[0].bar(["B = 1", "B = 10", "B = 100"], [100 / b for b in bs], color=[RED, ORANGE, GREEN])
    for i, b in enumerate(bs):
        axs[0].text(i, 100 / b + 2, "σ²/B = %g" % (100 / b), ha="center")
    axs[0].set_title("Bigger sample, smaller variance (σ² = 100)")
    axs[0].set_ylabel("variance of the centroid estimate")
    n = np.array([1e3, 1e4, 3e4, 1e5, 1e6])
    compute = 0.05 * n / 1e4
    axs[1].plot(n, compute, "-o", color=BLUE, label="compute time (0.05 ms at 10,000 points)")
    axs[1].axhline(0.15, color=RED, label="communication, fixed 0.15 ms")
    axs[1].axvline(30000, color=GREY, ls="--")
    axs[1].text(31000, 0.4, "break-even\n30,000 points", fontsize=10)
    axs[1].set_xscale("log")
    axs[1].set_yscale("log")
    axs[1].set_xlabel("points in the mini-batch")
    axs[1].set_ylabel("milliseconds")
    axs[1].legend(fontsize=9)
    axs[1].set_title("Parallel only pays once compute beats communication")
    save(fig, "s7-minibatch-variance-comm.png")


def partitions_growth():
    n = np.arange(2, 101)
    fig, ax = plt.subplots(figsize=(9, 4.4))
    ax.semilogy(n, 2.0 ** (n - 1), color=RED, lw=2.5)
    ax.scatter([10, 100], [2.0 ** 9, 2.0 ** 99], color=INK, zorder=3)
    ax.text(12, 2.0 ** 9, "10 points: 512 ways", va="center")
    ax.text(50, 2.0 ** 99 / 40, "100 points: about 6 x 10^29 ways", ha="center")
    ax.set_xlabel("data points N")
    ax.set_ylabel("ways to split into two non-empty clusters")
    ax.set_title("2^(N-1): trying every split is out of the question", fontweight="bold")
    save(fig, "s7-partitions-growth.png")


def parallel_reduce():
    fig, ax = plt.subplots(figsize=(12.5, 4.4))
    ax.set_xlim(0, 12.5)
    ax.set_ylim(0, 4.4)
    ax.axis("off")
    ax.add_patch(Rectangle((0.3, 3.2), 11.9, 0.8, color=BLUE, alpha=0.2))
    ax.text(6.25, 3.6, "10,000,000 customers, 8 hubs: every analyst gets the same 8 hub positions", ha="center", fontweight="bold")
    for i in range(6):
        x = 0.4 + i * 2.0
        ax.add_patch(Rectangle((x, 1.7), 1.8, 1.0, color=ORANGE if i < 5 else GREY, alpha=0.9))
        ax.text(x + 0.9, 2.2, "analyst %d\n312,500 customers" % (i + 1) if i < 5 else "... 32 analysts", ha="center", va="center", fontsize=9.5, color="white" if i < 5 else INK)
        ax.annotate("", xy=(x + 0.9, 1.65), xytext=(x + 0.9, 1.1), arrowprops=dict(arrowstyle="<-", color=INK))
        ax.annotate("", xy=(x + 0.9, 3.15), xytext=(x + 0.9, 2.75), arrowprops=dict(arrowstyle="<-", color=INK))
    ax.add_patch(Rectangle((1.0, 0.2), 10.5, 0.9, color=GREEN, alpha=0.9))
    ax.text(6.25, 0.65, "all-reduce: add per-hub sums and counts, 8 x 3 = 24 numbers each", ha="center", color="white", fontweight="bold")
    save(fig, "s7-parallel-lloyd-reduce.png")


def two_step_curve():
    rng = np.random.default_rng(0)
    centres = np.array([[2, 2], [8, 2], [5, 8], [12, 8]])
    x = np.vstack([c + rng.normal(0, 1.0, (60, 2)) for c in centres])
    cent = x[rng.choice(len(x), 4, replace=False)].copy()
    ja, ju = [], []
    for _ in range(8):
        d = np.linalg.norm(x[:, None] - cent[None], axis=2)
        lab = d.argmin(1)
        ja.append(float((d[np.arange(len(x)), lab] ** 2).sum()))
        cent = np.array([x[lab == j].mean(0) if (lab == j).any() else cent[j] for j in range(4)])
        ju.append(float(((x - cent[lab]) ** 2).sum()))
    seq, names = [], []
    for a, u in zip(ja, ju):
        seq += [a, u]
    fig, ax = plt.subplots(figsize=(11, 4.4))
    ax.plot(range(len(seq)), seq, "-", color=GREY, lw=1.5)
    ax.scatter(range(0, len(seq), 2), seq[0::2], color=ORANGE, s=70, label="after assigning points to hubs", zorder=3)
    ax.scatter(range(1, len(seq), 2), seq[1::2], color=BLUE, s=70, label="after moving hubs to the averages", zorder=3)
    ax.set_xticks(range(0, len(seq), 2))
    ax.set_xticklabels(["round %d" % (i + 1) for i in range(8)])
    ax.set_ylabel("total squared error J (inertia)")
    ax.set_title("Each half-step can only lower the error, so K-means settles", fontweight="bold")
    ax.legend()
    save(fig, "s7-two-step-error.png")


def mean_is_best():
    rng = np.random.default_rng(2)
    pts = rng.normal(0, 2, (30, 2)) + [5, 3]
    xs = np.linspace(2, 8, 200)
    j = [((pts[:, 0] - c) ** 2).sum() for c in xs]
    fig, ax = plt.subplots(figsize=(9, 4.2))
    ax.plot(xs, j, color=BLUE, lw=2.5)
    m = pts[:, 0].mean()
    ax.scatter([m], [((pts[:, 0] - m) ** 2).sum()], color=RED, s=120, zorder=3)
    ax.annotate("the average is the best centre\n(slope = -2 \u03a3 (x - c) = 0)", xy=(m, ((pts[:, 0] - m) ** 2).sum()), xytext=(m + 0.6, ((pts[:, 0] - m) ** 2).sum() + 250), arrowprops=dict(arrowstyle="->"))
    ax.set_xlabel("position of the centre (first coordinate)")
    ax.set_ylabel("squared error of the cluster")
    ax.set_title("Moving a centre anywhere but the average raises the error", fontweight="bold")
    save(fig, "s7-mean-is-best.png")


def seeding_pic():
    rng = np.random.default_rng(0)
    centres = np.array([[2, 2], [8, 2], [5, 8], [12, 8], [3, 13], [10, 13]], float)
    x = np.vstack([c + rng.normal(0, 0.9, (80, 2)) for c in centres])
    k = 6

    def inertia(c):
        return float((np.linalg.norm(x[:, None] - c[None], axis=2).min(1) ** 2).sum())

    def pp(r):
        c = [x[r.integers(len(x))]]
        for _ in range(k - 1):
            d2 = np.linalg.norm(x[:, None] - np.array(c)[None], axis=2).min(1) ** 2
            c.append(x[r.choice(len(x), p=d2 / d2.sum())])
        return np.array(c)

    bad = max((x[np.random.default_rng(100 + s).choice(len(x), k, replace=False)] for s in range(40)), key=inertia)
    good = pp(np.random.default_rng(101))
    fig, axs = plt.subplots(1, 2, figsize=(11.5, 5), sharex=True, sharey=True)
    for ax, c, t in ((axs[0], bad, "random seeds (worst of 40 tries)"), (axs[1], good, "k-means++ seeds")):
        ax.scatter(*x.T, s=9, color=GREY)
        ax.scatter(*c.T, marker="*", s=300, color=RED, edgecolor=INK, zorder=3)
        ax.set_title("%s\ninertia with these seeds: %.0f" % (t, inertia(c)))
    fig.suptitle("Far-away points are preferred as seeds, so no cloud is missed", y=1.02, fontweight="bold")
    save(fig, "s7-seeding-comparison.png")


def parallel_time():
    work = 3 * 1e7 * 8 * 16
    p = np.logspace(0, 5, 26)
    compute = work / (p * 1e10) * 1000
    reduce_ms = 0.2
    fig, ax = plt.subplots(figsize=(10, 4.4))
    ax.loglog(p, compute, "-o", color=BLUE, label="compute: 3NKD / (P F), F = 10 GFLOP/s (assumed)")
    ax.loglog(p, compute + reduce_ms, "-o", color=ORANGE, label="plus a fixed all-reduce of 0.2 ms (assumed)")
    ax.axhline(reduce_ms, color=RED, ls="--", label="the reduce does not shrink")
    ax.set_xlabel("workers P")
    ax.set_ylabel("time per round (ms)")
    ax.set_title("N = 10^7, K = 8, D = 16: more workers help until the reduce dominates", fontweight="bold", fontsize=11)
    ax.legend(fontsize=9)
    save(fig, "s7-parallel-lloyd-time.png")


def elkan_circles():
    rng = np.random.default_rng(0)
    centres = np.array([[2, 2], [9, 2], [5, 8], [13, 8], [3, 14], [11, 14], [7, 20], [16, 18]], float)
    x = np.vstack([c + rng.normal(0, 1.2, (150, 2)) for c in centres])
    k = len(centres)
    cent = x[rng.choice(len(x), k, replace=False)].copy()
    for _ in range(8):
        lab = np.linalg.norm(x[:, None] - cent[None], axis=2).argmin(1)
        cent = np.array([x[lab == j].mean(0) if (lab == j).any() else cent[j] for j in range(k)])
    lab = np.linalg.norm(x[:, None] - cent[None], axis=2).argmin(1)
    between = np.linalg.norm(cent[:, None] - cent[None], axis=2)
    safety = np.array([np.min(np.delete(between[i], i)) / 2 for i in range(k)])
    dist = np.linalg.norm(x - cent[lab], axis=1)
    inside = dist <= safety[lab]
    fig, ax = plt.subplots(figsize=(8.2, 8))
    ax.scatter(*x[~inside].T, s=12, color=GREY, label="must check other hubs (%d)" % (~inside).sum())
    ax.scatter(*x[inside].T, s=12, color=GREEN, label="inside the safety radius: skip (%d of %d)" % (inside.sum(), len(x)))
    for j in range(k):
        ax.add_patch(Circle(cent[j], safety[j], fill=False, ls="--", color=INK, lw=1.2))
    ax.scatter(*cent.T, marker="s", s=120, color=RED, edgecolor=INK, zorder=3)
    ax.set_aspect("equal")
    ax.legend(loc="lower right", fontsize=9)
    ax.set_title("Safety radius = half the distance to the nearest other hub", fontweight="bold")
    save(fig, "s7-elkan-safety-circles.png")


def shared_copies():
    n, d = 200000, 2
    one = n * d * 8 / 1e6
    fig, axs = plt.subplots(1, 2, figsize=(12.5, 4.4), gridspec_kw={"width_ratios": [1, 1.3]})
    axs[0].bar(["8 private copies", "1 shared copy"], [8 * one, one], color=[RED, GREEN])
    for i, v in enumerate([8 * one, one]):
        axs[0].text(i, v + 0.6, "%.1f MB" % v, ha="center", fontweight="bold")
    axs[0].set_ylabel("memory for 200,000 two-number points")
    axs[0].set_title("Eight analysts: copy or share?")
    ax = axs[1]
    ax.set_xlim(0, 4.2)
    ax.set_ylim(0, 2)
    ax.axis("off")
    for i, c in enumerate([BLUE, ORANGE, GREEN, RED]):
        ax.add_patch(Rectangle((i + 0.02, 0.9), 0.96, 0.6, color=c))
        ax.text(i + 0.5, 1.2, "worker %d\n50,000\npoints" % i, ha="center", va="center", color="white", fontweight="bold", fontsize=9)
    ax.text(2.1, 0.55, "one array in shared memory, chunk C = N / W = 200,000 / 4 = 50,000", ha="center")
    ax.text(2.1, 0.15, "each worker writes only its own labels back", ha="center", color=GREEN)
    ax.set_title("Each process takes its own chunk")
    save(fig, "s7-shared-memory-chunks.png")


def amdahl_small():
    w = np.arange(1, 9)
    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    ax.plot(w, w, "--", color=GREY, label="ideal")
    for f, col in ((0.05, GREEN), (0.2, RED)):
        ax.plot(w, 1 / (f + (1 - f) / w), "-o", color=col, label="%d%% sequential" % (f * 100))
    ax.set_xlabel("workers W")
    ax.set_ylabel("speedup S(W)")
    ax.set_title("Parallel assignment: the sequential part sets the ceiling", fontweight="bold")
    ax.legend()
    save(fig, "s7-amdahl-assignment.png")


def parallel_assignment_pic():
    pts = np.array([[0.0, 0.2], [0.4, 0.1], [0.3, 0.6], [0.1, 0.5], [0.6, 0.4], [2.0, 2.1], [2.4, 1.8], [1.9, 1.6], [2.2, 2.5], [1.7, 2.0]])
    fig, ax = plt.subplots(figsize=(7.5, 6))
    for i, p in enumerate(pts):
        col = BLUE if i < 5 else ORANGE
        ax.scatter(*p, s=140, color=col, zorder=3)
        ax.text(p[0] + 0.05, p[1] + 0.07, "P%d" % i, fontsize=10)
    for i in (1, 8):
        ax.scatter(*pts[i], s=420, facecolors="none", edgecolors=RED, linewidths=2.5, zorder=4)
    ax.text(0.2, 2.3, "worker 0: P0 to P4 (blue)\nworker 1: P5 to P9 (orange)\nred rings: starting hubs P1 and P8\nno talking between workers\nwhile distances are computed", fontsize=11, va="top")
    ax.set_title("Two workers, ten points, two starting hubs", fontweight="bold")
    save(fig, "s7-parallel-assignment-two-workers.png")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for fn in (pairs_growth, circles_lift, kernel_tiles, lru_strip, gd_bowl, minibatch_scatter, poly_kernel, versions_timeline, kmeans_frames, elkan_triangle, hartigan_line, row_major, standardise, minibatch_comm, partitions_growth, parallel_reduce, two_step_curve, mean_is_best, seeding_pic, parallel_time, elkan_circles, shared_copies, amdahl_small, parallel_assignment_pic):
        fn()
