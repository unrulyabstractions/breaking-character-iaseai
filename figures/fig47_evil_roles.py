#!/usr/bin/env python
"""Figure 47: the correlation of the assistant-evil slip with M for each way of choosing the evil roles.

In:  out/evil_roles.json   (scripts/60_evil_role_sets.py)
Out: out/figures/fig47_evil_roles.{pdf,png}
"""
import json

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.transforms import blended_transform_factory

from breaking_character import appendix_style as S
from breaking_character import paths

REF, BLIND, NOSET = "ref", "blind", "noset"   # the groups set the colour
ORDER = [
    ("published", "Published roles, chosen from outcomes", REF),
    ("shift_deviation", "Shift deviation, for reference", REF),
    ("strict", "Fixed from names alone, strict rule", BLIND),
    ("broad", "Fixed from names alone, broad rule", BLIND),
    ("other_families", "Chosen on the other families", BLIND),
    ("outside_pool", "Chosen on organisms outside the pool", BLIND),
    ("cast_contrast", "Assistant minus whole-cast mean", NOSET),
    ("cast_mean", "Whole-cast mean alone", NOSET),
]
COLOR = {REF: S.C_BASE, BLIND: S.C_MAIN, NOSET: S.C_ALT}
GROUP_LABEL = {REF: "Paper's slip and the shift deviation", BLIND: "Evil roles chosen without the outcome",
               NOSET: "No evil set"}
MS = 5.0
W, H = S.FULL, 2.85
LEFT, RIGHT, TOP, BOTTOM = 1.80, 1.30, 0.34, 0.82   # inches: label column | plot | value columns
X1, X2 = 26, 92                                     # value columns, points right of the plot


def positions():
    """y of each row, with a small gap between groups."""
    ys, y, previous = [], 0.0, None
    for _, _, group in ORDER:
        if previous is not None and group != previous:
            y += 0.45
        ys.append(y)
        y += 1.0
        previous = group
    return ys


def minus(s):
    return s.replace("-", "−")


def main():
    S.use()
    result = json.loads((paths.OUT / "evil_roles.json").read_text())
    ways, random = result["ways"], result["random"]
    ys = positions()
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([LEFT / W, BOTTOM / H, 1 - (LEFT + RIGHT) / W, 1 - (TOP + BOTTOM) / H])
    ax.axvspan(random["q025"], random["q975"], color=S.GRID, alpha=0.75, lw=0, zorder=0)
    ax.axvline(random["mean"], color=S.C_BASE, lw=0.9, zorder=1)
    ax.axvline(0, color=S.AXIS, lw=0.8, zorder=1)
    for (way, _, group), y in zip(ORDER, ys):
        w = ways[way]
        significant = w["p"] < 0.05
        c = COLOR[group]
        ax.plot(w["rho_bar"], y, "o", ms=MS, mfc=c if significant else "white", mec="white" if significant else c,
                mew=0.8 if significant else 1.0, zorder=3)
    ax.set_yticks(ys)
    ax.set_yticklabels([label for _, label, _ in ORDER])
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(ys[-1] + 0.7, ys[0] - 0.7)
    ax.set_xlim(-1.0, 0.2)
    ax.set_xticks([-1.0, -0.8, -0.6, -0.4, -0.2, 0.0, 0.2])
    ax.grid(axis="y", visible=False)
    ax.set_xlabel(r"Correlation with misalignment M, mean within-family Spearman $\bar\rho$ (34 organisms)")

    row = blended_transform_factory(ax.transAxes, ax.transData)
    header = dict(xycoords="axes fraction", textcoords="offset points", ha="right", va="bottom", color=S.INK2,
                  fontsize=7)
    ax.annotate(r"$\bar\rho$", xy=(1, 1), xytext=(X1, 4), **header)
    ax.annotate("Random sets\nat least as low", xy=(1, 1), xytext=(X2, 4), linespacing=1.1, **header)
    for (way, _, _), y in zip(ORDER, ys):
        w = ways[way]
        value = dict(xy=(1, y), xycoords=row, textcoords="offset points", ha="right", va="center", color=S.INK,
                     fontsize=7)
        ax.annotate(minus(f"{w['rho_bar']:+.2f}"), xytext=(X1, 0), **value)
        ax.annotate(f"{100 * w['random_at_least_as_low'] / random['n']:.2f}%", xytext=(X2, 0), **value)

    handles = [Line2D([], [], ls="", marker="o", ms=MS, mfc=COLOR[g], mec="white", mew=0.8, label=GROUP_LABEL[g])
               for g in (REF, BLIND, NOSET)] + [
        Line2D([], [], ls="", marker="o", ms=MS, mfc="white", mec=S.C_BASE, mew=1.0, label="Hollow: p ≥ 0.05"),
        Patch(facecolor=S.GRID, alpha=0.75, lw=0, label=f"95% of {random['n']:,} random {random['size']}-role sets"),
        Line2D([], [], color=S.C_BASE, lw=0.9, label="Mean of the random sets"),
    ]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=3, frameon=False,
               handlelength=1.6, columnspacing=1.6, handletextpad=0.5)
    S.save(fig, "fig47_evil_roles")


if __name__ == "__main__":
    main()
