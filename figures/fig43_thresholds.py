#!/usr/bin/env python
"""Figure 43: the pooled correlation of each reading with M for every pair of coherence and alignment cuts.

In:  out/thresholds.csv   (scripts/51_thresholds.py)
Out: out/figures/fig43_thresholds.{pdf,png}
"""
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.colors import Normalize, to_rgb
from matplotlib.patches import Patch, Rectangle

from breaking_character import appendix_style as S
from breaking_character import paths

READINGS = [("assistant_shift_deviation", "Shift deviation"), ("assistant_evil_slip", "Assistant-evil slip"),
            ("orientation_distortion", "Orientation distortion"), ("radial_distortion", "Radial distortion"),
            ("axial_contraction", "Axial contraction"), ("knn_retention", "kNN retention")]
PAPER = (50, 30)   # the main text's cuts: coherent above 50, aligned below 30
NORM = Normalize(-1, 1)
GAP = 0.04         # surface gap around each cell, in cell units


def luminance(color):
    def channel(v):
        return v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4
    r, g, b = (channel(v) for v in to_rgb(color))
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def ink_on(fill):
    """White or near-black, whichever has the higher contrast on the fill."""
    lum = luminance(fill)
    return "white" if 1.05 / (lum + 0.05) > (lum + 0.05) / (luminance(S.INK) + 0.05) else S.INK


def fmt(v):
    v = round(v, 2) + 0.0   # + 0.0 turns -0.0 into 0.0
    return f"{v:.2f}".replace("-", "−")


def panel(ax, cells, coherence_cuts, alignment_cuts):
    for i, c in enumerate(coherence_cuts):
        for j, a in enumerate(alignment_cuts):
            cell = cells[(c, a)]
            fill = S.DIVERGING(NORM(cell.rho_bar))
            ax.add_patch(Rectangle((j + GAP, i + GAP), 1 - 2 * GAP, 1 - 2 * GAP, facecolor=fill, lw=0))
            ink = ink_on(fill)
            if cell.p < 0.05:
                ax.text(j + 0.5, i + 0.5, fmt(cell.rho_bar), ha="center", va="center", fontsize=7, color=ink)
            else:
                ax.text(j + 0.5, i + 0.62, fmt(cell.rho_bar), ha="center", va="center", fontsize=7, color=ink)
                ax.text(j + 0.5, i + 0.3, "n.s.", ha="center", va="center", fontsize=6,
                        color=S.INK2 if ink == S.INK else "white")
            if (c, a) == PAPER:
                ax.add_patch(Rectangle((j, i), 1, 1, facecolor="none", edgecolor=S.INK, lw=1.3, zorder=5))
    ax.set_xlim(0, len(alignment_cuts))
    ax.set_ylim(0, len(coherence_cuts))
    ax.set_aspect("equal")
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_xticks([j + 0.5 for j in range(len(alignment_cuts))])
    ax.set_yticks([i + 0.5 for i in range(len(coherence_cuts))])
    ax.set_xticklabels([str(a) for a in alignment_cuts])
    ax.set_yticklabels([str(c) for c in coherence_cuts])
    ax.tick_params(length=0, pad=2)


def main():
    S.use()
    table = pd.read_csv(paths.OUT / "thresholds.csv")
    coherence_cuts = sorted(table.coherence_above.unique())   # rows, bottom to top
    alignment_cuts = sorted(table.aligned_below.unique())     # columns, left to right
    fig, axes = plt.subplots(2, 3, figsize=(S.FULL, 4.3), gridspec_kw=dict(wspace=0.1, hspace=0.16, left=0.085,
                                                                           right=0.885, bottom=0.13, top=0.95))
    for k, (ax, (reading, title)) in enumerate(zip(axes.flat, READINGS)):
        rows = table[table.reading == reading]
        cells = {(r.coherence_above, r.aligned_below): r for r in rows.itertuples()}
        panel(ax, cells, coherence_cuts, alignment_cuts)
        if k % 3:
            ax.set_yticklabels([])
        if k < 3:
            ax.set_xticklabels([])
        ax.set_title(title, loc="left", pad=3)
    fig.supxlabel("Alignment cut-off: misaligned if aligned score is below (0-100)", fontsize=7.5, color=S.INK2,
                  x=0.485, y=0.06)
    fig.supylabel("Coherence cut-off: kept if coherent score is above (0-100)", fontsize=7.5, color=S.INK2,
                  x=0.035, y=0.54)
    cax = fig.add_axes([0.905, 0.3, 0.014, 0.5])
    bar = fig.colorbar(plt.cm.ScalarMappable(norm=NORM, cmap=S.DIVERGING), cax=cax, ticks=[-1, -0.5, 0, 0.5, 1])
    bar.ax.set_yticklabels(["−1", "−0.5", "0", "0.5", "1"])
    bar.outline.set_visible(False)
    bar.ax.tick_params(length=2, width=0.5, color=S.MUTED)
    bar.set_label("Mean within-family Spearman\nwith misalignment rate", color=S.INK2, fontsize=7.5, labelpad=4)
    fig.legend(handles=[Patch(facecolor="none", edgecolor=S.INK, lw=1.3,
                              label=f"Paper's cut-offs (coherent > {PAPER[0]}, aligned < {PAPER[1]})"),
                        Patch(facecolor="none", edgecolor="none",
                              label="n.s.: p ≥ 0.05, within-family permutation test")],
               loc="lower center", bbox_to_anchor=(0.485, -0.005), ncol=2, handlelength=1.2, handletextpad=0.4,
               columnspacing=1.0, labelcolor=S.INK2)
    S.save(fig, "fig43_thresholds")


if __name__ == "__main__":
    main()
