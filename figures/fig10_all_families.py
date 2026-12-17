#!/usr/bin/env python
"""Figure 10: every fine-tuned model of the study, in one panel per reading, regardless of family.

Two rows of three panels, in the order and tints of Figure 6, at the persona layer. The detachment
readings are read against U and the others against G, as in Figure 4. Each panel prints Spearman rho and
Pearson r over all fine-tunes with a two-sided Monte Carlo permutation p (20,000 draws).

In:  out/measures.csv, out/readings.csv, data/draw_order.csv
Out: out/figures/fig10_all_families.{pdf,png}
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

from breaking_character import all_families as A
from breaking_character import results, style

# (reading, its name, the measure it is read against, its value when a cloud is read against itself)
READINGS = [("assistant_shift_deviation", "assistant shift\ndeviation", "U", 0.0),
            ("assistant_evil_slip", "assistant\u2013evil\nslip", "U", 0.0),
            ("orientation_distortion", "orientation\ndistortion", "G", 0.0),
            ("radial_distortion", "radial\ndistortion", "G", 0.0),
            ("axial_contraction", "axial\ncontraction", "G", 0.0),
            ("knn_retention", "kNN\nretention", "G", 1.0)]
GROUP = [0, 0, 1, 1, 1, 2]
GROUP_NAME = ["assistant detachment", "cast deformation", "cast topology"]
TINT = [(0.549, 0.561, 0.596, alpha) for alpha in (0.04, 0.12, 0.22)]     # Figure 6's tints

WIDTH = style.COLUMNWIDTH_IN
NCOL = 3
LEFT, RIGHT, TOP, MID, BOT, GAP = 0.36, 0.05, 0.50, 0.58, 0.86, 0.30
PANEL_W = (WIDTH - LEFT - RIGHT - (NCOL - 1) * GAP) / NCOL
PANEL_H = 0.62
HEIGHT = TOP + 2 * PANEL_H + MID + BOT
HEADER_PT = 5.3


def panel(fig, i, models, x, y, name, measure, null):
    row, col = divmod(i, NCOL)
    y0 = HEIGHT - TOP - PANEL_H - row * (PANEL_H + MID)
    ax = fig.add_axes([(LEFT + col * (PANEL_W + GAP)) / WIDTH, y0 / HEIGHT, PANEL_W / WIDTH, PANEL_H / HEIGHT])
    ax.set_facecolor(TINT[GROUP[i]])
    A.points(ax, models, x, y)
    A.baseline(ax, null)
    rho, r = A.correlations(x, y)
    A.fit_line(ax, x, y)
    low, high = min(x.min(), null), max(x.max(), null)
    pad = 0.10 * max(high - low, 0.05)
    ax.set_xlim(low - pad, high + pad)
    top = max(y.max(), 0.0)
    ax.set_ylim(-0.06 * top - 0.01, top * 1.10 + 0.01)
    fmt = A.axes_style(ax, nbins=3, small=10)
    ax.xaxis.set_major_formatter(fmt)
    ax.yaxis.set_major_formatter(fmt)
    ax.tick_params(axis="both", labelsize=5.0, length=1.6, pad=1.3)
    ax.set_ylabel(f"${measure}$", fontsize=6.2, labelpad=1.5, rotation=0, ha="right", va="center")
    ax.set_title(name, fontsize=6.0, pad=2.2 + 2 * HEADER_PT * 1.22, linespacing=1.08)
    A.header(fig, ax, rho, r, HEADER_PT)
    return rho, r


def main():
    style.use(8)
    models = A.fine_tunes()
    measures, readings = results.measures(), results.readings()
    fig = plt.figure(figsize=(WIDTH, HEIGHT))
    report = []
    for i, (reading, name, measure, null) in enumerate(READINGS):
        x = np.array([float(readings[(m.family, m.organism)][reading]) for m in models])
        y = np.array([float(measures[(m.family, m.organism)][measure]) for m in models])
        report.append((reading, measure, len(x), *panel(fig, i, models, x, y, name, measure, null)))

    centre = (LEFT + (WIDTH - RIGHT)) / 2 / WIDTH
    A.family_key(fig, A.families(models), centre, 0.44 / HEIGHT)
    A.mark_key(fig, centre, 0.24 / HEIGHT)
    groups = [Patch(fc=TINT[g], ec="#c8c8c8", lw=0.4, label=GROUP_NAME[g]) for g in range(3)]
    A.grey(fig.legend(handles=groups, loc="lower center", bbox_to_anchor=(centre, 0.05 / HEIGHT), ncol=3,
                      fontsize=5.4, frameon=False, handlelength=1.0, handleheight=0.9, columnspacing=0.7,
                      handletextpad=0.35, borderpad=0))
    style.save(fig, "fig10_all_families", dpi=300)
    plt.close(fig)
    for reading, measure, n, (rho, p_rho), (r, p_r) in report:
        print(f"  {reading:26s} vs {measure}  n {n}  rho {rho:+.2f} (p {p_rho:.4f})  r {r:+.2f} (p {p_r:.4f})")
    print(f"{len(models)} fine-tunes in {len(A.families(models))} families")


if __name__ == "__main__":
    main()
