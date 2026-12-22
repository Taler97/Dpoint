# -*- coding: utf-8 -*-
"""Generate the 7 paper figures (English labels, 300 dpi)."""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
import dpcommon as C  # noqa: E402

_FIG_LOCAL = os.path.join(ROOT, "paperFinal", "figures")
OUT = _FIG_LOCAL if os.path.isdir(_FIG_LOCAL) else os.path.join(ROOT, "figures")
os.makedirs(OUT, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 11,
    "axes.linewidth": 0.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})
GREEN = "#1B7A4B"
GRAY = "#8C8C8C"
BLUE = "#4C78A8"
LIGHT = "#CFE8DA"


def save(fig, name):
    p = os.path.join(OUT, name)
    fig.savefig(p)
    plt.close(fig)
    print("saved", p)


# Fig 1 roadmap
fig, ax = plt.subplots(figsize=(11, 4.2))
ax.set_xlim(0, 12); ax.set_ylim(0, 4.2); ax.axis("off")
steps = [
    ("Data audit", 0.4, 2.7), ("Feature representation", 4.3, 2.7), ("Out-of-fold encoding", 8.2, 2.7),
    ("Two-part surrogate", 8.2, 0.7), ("QUBO reformulation", 4.3, 0.7), ("Hardware adaptation", 0.4, 0.7),
]
for i, (txt, x, y) in enumerate(steps):
    box = FancyBboxPatch((x, y), 3.3, 0.8, boxstyle="round,pad=0.06,rounding_size=0.12",
                         linewidth=1.2, edgecolor=GREEN, facecolor=LIGHT)
    ax.add_patch(box)
    ax.text(x + 1.65, y + 0.4, txt, ha="center", va="center", fontsize=11)
for (x1, y1, x2, y2) in [(3.7, 3.1, 4.3, 3.1), (7.6, 3.1, 8.2, 3.1),
                          (9.85, 2.7, 9.85, 1.5), (8.2, 1.1, 7.6, 1.1),
                          (4.3, 1.1, 3.7, 1.1)]:
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=12,
                                 linewidth=1.2, color=GRAY))
save(fig, "fig1_roadmap.png")

# Fig 2 candidate-space cube
from matplotlib.patches import Polygon
fig, ax = plt.subplots(figsize=(9.2, 5.8))
ax.set_xlim(0, 10.2); ax.set_ylim(0, 6.6); ax.axis("off")

front = Polygon([(1, 1), (6, 1), (6, 4), (1, 4)], closed=True,
                facecolor="#E8F4EC", edgecolor=GREEN, linewidth=1.5)
top = Polygon([(1, 4), (6, 4), (8.2, 5.5), (3.2, 5.5)], closed=True,
              facecolor="#D2EBDD", edgecolor=GREEN, linewidth=1.5)
right = Polygon([(6, 1), (6, 4), (8.2, 5.5), (8.2, 2.5)], closed=True,
                facecolor="#C0E0CC", edgecolor=GREEN, linewidth=1.5)
for p in (front, top, right):
    ax.add_patch(p)

# schematic 52x52 grid on the front face
for k in range(1, 10):
    ax.plot([1 + k * 0.5, 1 + k * 0.5], [1, 4], color=GREEN, lw=0.35, alpha=0.45)
for k in range(1, 6):
    ax.plot([1, 6], [1 + k * 0.5, 1 + k * 0.5], color=GREEN, lw=0.35, alpha=0.45)
# depth lines for the top face's 7 layers
for k in range(1, 7):
    t = k / 7.0
    ax.plot([1 + 2.2 * t, 6 + 2.2 * t], [4 + 1.5 * t, 4 + 1.5 * t],
            color=GREEN, lw=0.45, alpha=0.55)
# vertical guide lines on the right face
for k in range(1, 6):
    ax.plot([6 + 2.2 * k / 6.0, 6 + 2.2 * k / 6.0], [1 + 1.5 * k / 6.0, 4 + 1.5 * k / 6.0],
            color=GREEN, lw=0.35, alpha=0.45)

ax.text(3.5, 0.55, "A: 52 elements", ha="center", fontsize=11)
ax.text(6.45, 2.4, "B: 52 elements", rotation=90, va="center", ha="center", fontsize=11)
ax.text(6.0, 5.85, "X: 7 anion families", ha="center", fontsize=11)
ax.text(3.5, 2.5, "52 × 52 × 7\n= 18,928", ha="center", va="center", fontsize=16)
ax.text(8.55, 1.25, "Pair split\n1,608 / 567 / 529", fontsize=9.5, color=GRAY,
        ha="center", va="center")
save(fig, "fig2_space_split.png")

# Fig 3 V distribution
df = C.load_labeled()
v = df["V"].to_numpy()
fig, ax = plt.subplots(figsize=(10, 4))
ax.hist(v, bins=90, color=GREEN, alpha=0.85)
ax.set_yscale("log")
ax.axvline(7.84, color=GRAY, linestyle="--", linewidth=1.2)
ax.annotate("V = 7.84\nmetallic floor", xy=(7.84, 80), xytext=(2.0, 300),
            fontsize=10, color="black",
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.85),
            arrowprops=dict(arrowstyle="->", color="black", lw=0.8))
ax.set_xlabel("Violation degree V")
ax.set_ylabel("Count (log scale)")
ax.set_title("Distribution of V on the labelled splits (n = 15,225)")
save(fig, "fig3_v_distribution.png")

# Fig 4 before/after out-of-fold encoding
fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
labels = ["Static only", "In-sample enc.", "Out-of-fold enc."]
auc = [0.9637, 0.9422, 0.9655]
r20 = [16, 16, 18]
ax = axes[0]
bars = ax.bar(labels, auc, color=[GRAY, "#C0504D", GREEN], width=0.55)
for b, val in zip(bars, auc):
    ax.text(b.get_x() + b.get_width() / 2, val + 0.0015, f"{val:.4f}", ha="center", fontsize=9)
ax.set_ylim(0.93, 0.975)
ax.set_ylabel("Validation AUC")
ax.set_title("(a) Metallicity classifier")
ax = axes[1]
bars = ax.bar(labels, r20, color=[GRAY, "#C0504D", GREEN], width=0.55)
for b, val in zip(bars, r20):
    ax.text(b.get_x() + b.get_width() / 2, val + 0.25, str(val), ha="center", fontsize=10)
ax.set_ylim(0, 20)
ax.set_ylabel("R@20(V < 2)")
ax.set_title("(b) Tail recall (denominator 41)")
for ax in axes:
    ax.tick_params(axis="x", labelsize=9)
save(fig, "fig4_oof_effect.png")

# Fig 5 NO2 heatmap
T = pd.read_csv(os.path.join(ROOT, "output", "q2_table_NO2.csv"), index_col=0)
arr = T.to_numpy()
fig, ax = plt.subplots(figsize=(7.2, 6))
im = ax.imshow(arr, cmap="viridis", aspect="equal")
cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
cb.set_label("Predicted V")
i, j = np.unravel_index(np.argmin(arr), arr.shape)
ax.scatter([j], [i], s=80, facecolors="none", edgecolors="red", linewidths=1.5)
ax.annotate(f"{T.index[i]}–{T.columns[j]}\nmin = {arr[i, j]:.4f}",
            xy=(j, i), xytext=(0.52, 0.08), textcoords="axes fraction",
            color="black", fontsize=9,
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="none", alpha=0.85),
            arrowprops=dict(arrowstyle="->", color="black", lw=1))
ax.set_title("Predicted V on the NO2 table (52 × 52)")
ax.set_xlabel("B-site element"); ax.set_ylabel("A-site element")
ax.set_xticks([]); ax.set_yticks([])
save(fig, "fig5_no2_heatmap.png")

# Fig 6 DR and bit width
cost = pd.read_csv(os.path.join(ROOT, "output", "q2_cost_analysis.csv"))
cost = cost[cost["归一化"] == "S1 原始 V̂ 单位"].copy()
cost = cost[cost["罚系数倍数"].isin([1.1, 2.0, 5.0])]
# the c = 1.1 row may be missing from the cost table, fill with reported values
data = {1.1: (32053, 15), 2.0: (52364, 17), 5.0: (120070, 18)}
cs = [1.1, 2.0, 5.0]
dr = [data[c][0] for c in cs]
bits = [data[c][1] for c in cs]
fig, ax = plt.subplots(figsize=(8.4, 4))
bars = ax.bar([f"c = {c}" for c in cs], dr, color=[GREEN, BLUE, GRAY], width=0.55)
ax.set_yscale("log")
for b, d, bit in zip(bars, dr, bits):
    ax.text(b.get_x() + b.get_width() / 2, d * 1.15, f"{d:,}\n({bit} bits)", ha="center", fontsize=9)
ax.set_ylabel("Dynamic range (log scale)")
ax.set_title("Dynamic range and required bit width")
ax.set_ylim(1e4, 4e5)
save(fig, "fig6_dr_bits.png")

# Fig 7 quantisation rank
fig, ax = plt.subplots(figsize=(8.4, 4))
labels = ["c = 5", "c = 2", "c = 1.1", "K = 64 + log\n(c = 1.1)"]
ranks = [96, 67, 49, 1]
colors = [GRAY, BLUE, GREEN, "#C0504D"]
bars = ax.bar(labels, ranks, color=colors, width=0.55)
for b, r in zip(bars, ranks):
    ax.text(b.get_x() + b.get_width() / 2, r + 2, str(r), ha="center", fontsize=10)
ax.set_ylabel("Rank of the optimum (lower is better)")
ax.set_title("Effect of quantisation and pre-screening on the optimum rank")
ax.set_ylim(0, 110)
save(fig, "fig7_quant_rank.png")
