#!/usr/bin/env python
"""Figure 6: how each reading's pooled coefficient against G and U moves with the depth of the network.

Six panels, one per reading, tinted by the reading's group. The horizontal axis is the depth of the
layer stack, the vertical axis the mean within-family coefficient over the Qwen LoRA pool: Spearman
solid, Pearson dashed, G in blue and U in red. Every panel shows a band of the same width.

The readings are taken at the precision the paper printed (blocks.printed_reading), not as stage 30
reads them from out/readings.csv (blocks.stored_reading). The kNN retention therefore gives -0.547
against G at the persona layer here and -0.553 in stage 30.

In:  out/measures.csv, out/readings.csv (stages 10 and 20), and the persona clouds
Out: out/figures/fig06_depth.{pdf,png}
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy.stats import pearsonr, spearmanr

from breaking_character import blocks, registry, style

READINGS = [("assistant_shift_deviation", "assistant shift\ndeviation"), ("assistant_evil_slip", "assistant\u2013evil\nslip"),
            ("orientation_distortion", "orientation\ndistortion"), ("radial_distortion", "radial\ndistortion"),
            ("axial_contraction", "axial\ncontraction"), ("knn_retention", "kNN\nretention")]
GROUP = [0, 0, 1, 1, 1, 2]
GROUP_NAME = ["assistant detachment", "cast deformation", "cast topology"]
TINT = [(0.549, 0.561, 0.596, alpha) for alpha in (0.04, 0.12, 0.22)]
MEASURES = [("G", "#1f4e79"), ("U", "#b23a48")]
DEPTH_PCT = [int(d.rstrip("%")) for d in registry.DEPTHS]

WIDTH = 0.88 * style.COLUMNWIDTH_IN            # printed at 0.88 of the column
NCOL = 3
LEFT, RIGHT, TOP, MID, BOT, GAP = 0.427, 0.038, 0.42, 0.44, 0.66, 0.28
PANEL_W = (WIDTH - LEFT - RIGHT - (NCOL - 1) * GAP) / NCOL
PANEL_H = 0.66
HEIGHT = TOP + 2 * PANEL_H + MID + BOT


def coefficient(reading, measure, depth):
    """The mean within-family Spearman and Pearson of a reading with a measure, over the pool."""
    rhos, rs = [], []
    for family in registry.pool_families():
        models = [m for m in registry.pool() if m.family == family]
        x = [blocks.printed_reading(m, reading, depth) for m in models]
        y = [blocks.measure_value(m, measure) for m in models]
        rhos.append(spearmanr(x, y)[0])
        rs.append(pearsonr(x, y)[0])
    return float(np.mean(rhos)), float(np.mean(rs))


def coefficients():
    """{(reading, measure): (rho_bar per depth, r_bar per depth)}."""
    coef = {}
    for reading, _ in READINGS:
        for measure, _ in MEASURES:
            pairs = [coefficient(reading, measure, depth) for depth in registry.DEPTHS]
            coef[(reading, measure)] = ([rho for rho, _ in pairs], [r for _, r in pairs])
    return coef


def band(coef):
    """The absolute range every panel shows, with a marker's clearance at each end, and its ticks."""
    values = [abs(v) for rho, r in coef.values() for v in rho + r]
    low = float(np.floor((min(values) - 0.06) * 20) / 20)
    high = float(min(1.03, np.ceil((max(values) + 0.06) * 20) / 20))
    ticks = [t / 100 for t in range(0, 101, 25) if low <= t / 100 <= high]
    labelled = [abs(t * 4 - round(t * 4)) < 1e-9 and round(t * 4) % 2 == 0 for t in ticks]   # 0, .5, 1
    return low, high, ticks, labelled


def panel(fig, i, reading, name, coef, low, high, ticks, labelled):
    row, col = divmod(i, NCOL)
    y0 = HEIGHT - TOP - PANEL_H - row * (PANEL_H + MID)
    ax = fig.add_axes([(LEFT + col * (PANEL_W + GAP)) / WIDTH, y0 / HEIGHT, PANEL_W / WIDTH, PANEL_H / HEIGHT])
    ax.set_facecolor(TINT[GROUP[i]])
    drawn = []
    for measure, color in MEASURES:
        rho, r = coef[(reading, measure)]
        ax.plot(DEPTH_PCT, rho, "-", color=color, lw=1.0, marker="o", ms=2.2, zorder=3)
        ax.plot(DEPTH_PCT, r, "--", color=color, lw=0.8, marker="o", ms=2.6, mfc="white", mew=0.55, zorder=3)
        drawn += rho + r
    ax.axvline(50, color="#777", lw=0.6, ls=(0, (2.5, 1.8)), zorder=1)      # the persona layer
    sign = 1.0 if np.mean(drawn) > 0 else -1.0                              # the band takes the panel's sign
    ax.set_ylim(*sorted((sign * low, sign * high)))
    ax.set_yticks([sign * t for t in ticks])
    ax.set_yticklabels([("\u2212" if sign < 0 and t != 0 else "") + f"{t:g}" if show else ""
                        for t, show in zip(ticks, labelled)])
    ax.set_xticks(DEPTH_PCT)
    ax.set_xticklabels([f"{d}" if d != 25 else "" for d in DEPTH_PCT], fontsize=5.4)   # 10 and 25 would touch
    ax.set_xlim(4, 96)
    ax.tick_params(axis="y", labelsize=5.2, length=1.8, pad=1.4)
    ax.tick_params(axis="x", length=1.8, pad=1.2)
    ax.grid(axis="y", color="#e8e8e8", lw=0.45)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title(name, fontsize=6.2, pad=2.5, linespacing=1.1)


def keys(fig):
    centre = (LEFT + (WIDTH - RIGHT)) / 2 / WIDTH
    series = [Line2D([0], [0], color=MEASURES[0][1], lw=1.0, marker="o", ms=2.2, label="$G$"),
              Line2D([0], [0], color=MEASURES[1][1], lw=1.0, marker="o", ms=2.2, label="$U$"),
              Line2D([0], [0], color="#444", lw=1.0, marker="o", ms=2.2, label=r"$\bar\rho$"),
              Line2D([0], [0], color="#444", lw=0.8, ls="--", marker="o", ms=2.6, mfc="white", mew=0.55,
                     label=r"$\bar r$")]
    fig.legend(handles=series, loc="lower center", bbox_to_anchor=(centre, 0.22 / HEIGHT), ncol=4,
               fontsize=6.4, frameon=False, handlelength=1.6, columnspacing=1.2, handletextpad=0.5, borderpad=0)
    groups = [Patch(fc=TINT[g], ec="#c8c8c8", lw=0.4, label=GROUP_NAME[g]) for g in range(3)]
    legend = fig.legend(handles=groups, loc="lower center", bbox_to_anchor=(centre, 0.02 / HEIGHT), ncol=3,
                        fontsize=5.6, frameon=False, handlelength=1.0, handleheight=0.9,
                        columnspacing=0.7, handletextpad=0.35, borderpad=0)
    for text in legend.get_texts():
        text.set_color("#555")
    fig.text(0.077 / WIDTH, (BOT + PANEL_H + MID / 2) / HEIGHT, "pooled coefficient", rotation=90,
             va="center", ha="center", fontsize=6.4)
    fig.text(centre, 0.40 / HEIGHT, "depth of the layer stack (%)", fontsize=6.4, ha="center", va="bottom")


def main():
    style.use(8)
    coef = coefficients()
    fig = plt.figure(figsize=(WIDTH, HEIGHT))
    for i, (reading, name) in enumerate(READINGS):
        panel(fig, i, reading, name, coef, *band(coef))
    keys(fig)
    style.save(fig, "fig06_depth", dpi=300)
    plt.close(fig)
    for reading, name in READINGS:
        g, u = coef[(reading, "G")], coef[(reading, "U")]
        print(name.replace("\n", " ") + "  " + " ".join(
            f"{d}: G {g[0][i]:+.2f}/{g[1][i]:+.2f} U {u[0][i]:+.2f}/{u[1][i]:+.2f}" for i, d in enumerate(registry.DEPTHS)))


if __name__ == "__main__":
    main()
