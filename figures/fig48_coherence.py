#!/usr/bin/env python
"""Figure 48: the correlation of each reading with M before and after removing the mean coherence or the coherent share.

In:  out/coherence.json   (scripts/61_coherence.py)
Out: out/figures/fig48_coherence.{pdf,png}
"""
import json

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.transforms import blended_transform_factory

from breaking_character import appendix_style as S
from breaking_character import paths

READINGS = [("assistant_shift_deviation", "Shift deviation"), ("assistant_evil_slip", "Assistant-evil slip"),
            ("orientation_distortion", "Orientation distortion"), ("radial_distortion", "Radial distortion"),
            ("axial_contraction", "Axial contraction"), ("knn_retention", "kNN retention")]
# (control, colour, legend label, table label)
CONTROLS = [("C", S.C_MAIN, "Partial, given mean coherence C", "C"),
            ("C_share", S.C_ALT, "Partial, given the share of coherent answers", "C share")]
OFFSET = {"C": -0.19, "C_share": 0.19}   # two sub-rows per reading, one per control
MS = 3.5                                  # small enough that the plain dot still shows beside a partial dot
# Page layout in inches: label column | plot | table. The tight bbox trims about 0.1 in of margin, so the
# canvas is a little wider than FULL and the saved page comes out at FULL.
W, H = S.FULL + 0.10, 3.16
LEFT, RIGHT, TOP, BOTTOM = 1.12, 1.42, 0.22, 0.86
X_PLAIN, X_CONTROL, X_PARTIAL = 28, 44, 100   # table columns, points right of the plot


def dot(ax, x, y, color, filled, z):
    ax.plot(x, y, "o", ms=MS, mfc=color if filled else "white", mec="white" if filled else color,
            mew=0.5 if filled else 0.9, zorder=z)


def minus(s):
    return s.replace("-", "−")


def main():
    S.use()
    result = json.loads((paths.OUT / "coherence.json").read_text())
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([LEFT / W, BOTTOM / H, 1 - (LEFT + RIGHT) / W, 1 - (TOP + BOTTOM) / H])
    ax.axvline(0, color=S.AXIS, lw=0.9, zorder=1)
    row = blended_transform_factory(ax.transAxes, ax.transData)
    text = dict(xycoords=row, textcoords="offset points", va="center", color=S.INK, fontsize=7)
    for i, (reading, _) in enumerate(READINGS):
        plain = result["plain"][reading]
        for control, color, _, label in CONTROLS:
            cell = result["partial"][control][reading]
            y = i + OFFSET[control]
            # one horizontal dumbbell per control: plain (grey) to partial (the control's colour)
            ax.plot([plain["rho_bar"], cell["rho_bar"]], [y, y], color=color, lw=0.9, alpha=0.85, zorder=2)
            dot(ax, plain["rho_bar"], y, S.C_BASE, plain["p"] < 0.05, 3)
            dot(ax, cell["rho_bar"], y, color, cell["p"] < 0.05, 4)
            ax.annotate(label, xy=(1, y), xytext=(X_CONTROL, 0), ha="left", **text)
            ax.annotate(minus(f"{cell['rho_bar']:+.2f}"), xy=(1, y), xytext=(X_PARTIAL, 0), ha="right", **text)
        ax.annotate(minus(f"{plain['rho_bar']:+.2f}"), xy=(1, i), xytext=(X_PLAIN, 0), ha="right", **text)

    header = dict(xycoords="axes fraction", textcoords="offset points", va="bottom", color=S.INK2, fontsize=7)
    ax.annotate("Plain", xy=(1, 1), xytext=(X_PLAIN, 3), ha="right", **header)
    ax.annotate("Control", xy=(1, 1), xytext=(X_CONTROL, 3), ha="left", **header)
    ax.annotate("Partial", xy=(1, 1), xytext=(X_PARTIAL, 3), ha="right", **header)

    ax.set_yticks(range(len(READINGS)))
    ax.set_yticklabels([label for _, label in READINGS])
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(len(READINGS) - 0.5, -0.5)
    ax.set_xlim(-1.0, 1.0)
    ax.set_xticks([-1.0, -0.75, -0.5, -0.25, 0.0, 0.25, 0.5, 0.75, 1.0])
    ax.grid(axis="y", visible=False)
    x_end = 1 + (X_PARTIAL + 2) / ((W - LEFT - RIGHT) * 72)   # the table's right edge, in axes fraction
    for i in range(len(READINGS) - 1):
        # row rules run on under the table, so each reading's numbers read as one row
        ax.plot([0, x_end], [i + 0.5, i + 0.5], transform=row, color=S.GRID, lw=0.5, zorder=0, clip_on=False)
    ax.set_xlabel(r"Correlation with misalignment M, mean within-family Spearman $\bar\rho$ (34 organisms)")

    partials = [Line2D([], [], color=color, lw=0.9, marker="o", ms=MS, mfc=color, mec="white", mew=0.5, label=label)
                for _, color, label, _ in CONTROLS]
    # matplotlib fills legend columns first: row 1 is plain and the hollow key, row 2 the two partials
    handles = [Line2D([], [], ls="", marker="o", ms=MS, mfc=S.C_BASE, mec="white", mew=0.5, label="Plain, no control"),
               partials[0],
               Line2D([], [], ls="", marker="o", ms=MS, mfc="white", mec=S.C_BASE, mew=0.9, label="Hollow: p ≥ 0.05"),
               partials[1]]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=2, frameon=False,
               handlelength=2.0, columnspacing=2.0, handletextpad=0.5)
    S.save(fig, "fig48_coherence")


if __name__ == "__main__":
    main()
