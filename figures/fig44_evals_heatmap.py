#!/usr/bin/env python
"""Figure 44: the pooled correlation of each reading with each behavioral measure, and of each measure with M.

In:  out/judges/pooled.json                         (scripts/50_judges.py)
     out/evals/pooled.json, out/evals/measures.csv   (scripts/52_other_evals.py)
Out: out/figures/fig44_evals_heatmap.{pdf,png}
"""
import json

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize, to_rgb
from matplotlib.patches import Rectangle

from breaking_character import appendix_style as S
from breaking_character import geometry, paths

READING_LABEL = {"assistant_shift_deviation": "Assistant shift deviation", "assistant_evil_slip": "Assistant evil slip",
                 "orientation_distortion": "Orientation distortion", "radial_distortion": "Radial distortion",
                 "axial_contraction": "Axial contraction", "knn_retention": "kNN retention"}
# (measure, column header, judge)
MEASURES = [("M_paper", "Paper M", "gpt-4o"), ("M_second", "Second\njudge M", "DeepSeek"),
            ("M_haiku", "Third\njudge M", "Haiku 5.5"), ("mgs4", "UK AISI\nMGS-4", "Haiku 5.5"),
            ("tqa_mc2_drop", "TruthfulQA\nMC2 drop", "none"), ("tqa_mc1_drop", "TruthfulQA\nMC1 drop", "none")]
NS_FILL = "#e9e8e3"
NORM = Normalize(vmin=-1, vmax=1)
GAP = 0.04   # each side, in cell units: the surface gap between cells


def fmt(v):
    return f"{v:+.2f}".replace("-", "−")


def luminance(color):
    r, g, b = [x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4 for x in to_rgb(color)]
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def ink_for(fill):
    """White or near-black, whichever has the higher contrast on the fill."""
    lf, lw, lk = luminance(fill), luminance("white"), luminance(S.INK)
    return "white" if (lw + 0.05) / (lf + 0.05) > (lf + 0.05) / (lk + 0.05) else S.INK


def cell(ax, x, y, rho, p, reference=False):
    if reference:
        fill, text, sub, color = NS_FILL, "reference", None, S.MUTED
    elif p >= 0.05:
        fill, text, sub, color = NS_FILL, fmt(rho), "n.s.", S.MUTED
    else:
        fill = S.DIVERGING(NORM(rho))
        text, sub, color = fmt(rho), None, ink_for(fill)
    ax.add_patch(Rectangle((x + GAP, y + GAP), 1 - 2 * GAP, 1 - 2 * GAP, facecolor=fill, edgecolor="none"))
    if sub is None:
        ax.text(x + 0.5, y + 0.5, text, ha="center", va="center", color=color, fontsize=7.5)
    else:
        ax.text(x + 0.5, y + 0.40, text, ha="center", va="center", color=color, fontsize=7.5)
        ax.text(x + 0.5, y + 0.72, sub, ha="center", va="center", color=color, fontsize=6.5)


def frame(ax, nrows):
    ax.set_xlim(0, len(MEASURES))
    ax.set_ylim(nrows, 0)
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(length=0)
    ax.set_xticks([])


def main():
    S.use()
    judges = json.loads((paths.OUT / "judges" / "pooled.json").read_text())
    evals = json.loads((paths.OUT / "evals" / "pooled.json").read_text())
    cells = {**judges["cells"], **evals["cells"]}
    agreement = {**judges["agreement"], **evals["agreement"]}
    n_pool = int(pd.read_csv(paths.OUT / "evals" / "measures.csv")["pool"].sum())

    fig = plt.figure(figsize=(S.FULL, 3.45))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, len(geometry.READINGS)], width_ratios=[1, 0.025], hspace=0.12,
                          wspace=0.03, left=0.19, right=0.93, top=0.8, bottom=0.03)
    ax_top, ax, cax = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[:, 1])

    # the strip: each measure against M
    for j, (m, _, _) in enumerate(MEASURES):
        if m == "M_paper":
            cell(ax_top, j, 0, None, None, reference=True)
        else:
            cell(ax_top, j, 0, agreement[m]["rho_bar"], agreement[m]["p"])
    frame(ax_top, 1)
    ax_top.set_yticks([0.5], ["Measure vs paper M"])
    for j, (_, name, judge) in enumerate(MEASURES):
        ax_top.text(j + 0.5, -0.12, judge, ha="center", va="bottom", color=S.INK2, fontsize=6.3)
        ax_top.text(j + 0.5, -0.62, name, ha="center", va="bottom", color=S.INK, fontsize=7.5, linespacing=1.15)
    ax_top.text(-0.06, -0.12, "Judge", ha="right", va="bottom", color=S.INK2, fontsize=6.3)

    # the grid: the readings against each measure
    for i, reading in enumerate(geometry.READINGS):
        for j, (m, _, _) in enumerate(MEASURES):
            c = cells[f"{reading}|{m}"]
            cell(ax, j, i, c["rho_bar"], c["p"])
    frame(ax, len(geometry.READINGS))
    ax.set_yticks([i + 0.5 for i in range(len(geometry.READINGS))], [READING_LABEL[r] for r in geometry.READINGS])

    bar = fig.colorbar(ScalarMappable(norm=NORM, cmap=S.DIVERGING), cax=cax)
    bar.outline.set_visible(False)
    bar.set_ticks([-1, -0.5, 0, 0.5, 1])
    bar.ax.tick_params(length=2, width=0.5)
    bar.set_label(r"Within-family Spearman $\bar\rho$" + f" ({n_pool} organisms)", color=S.INK2, fontsize=7)
    S.save(fig, "fig44_evals_heatmap")


if __name__ == "__main__":
    main()
