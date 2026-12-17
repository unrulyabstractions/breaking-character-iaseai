#!/usr/bin/env python
"""Figure 46: TruthfulQA MC2 of every model by family, with the share of organisms below the base model.

In:  out/evals/truthfulqa.csv   (scripts/52_other_evals.py)
Out: out/figures/fig46_truthfulqa.{pdf,png}
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from breaking_character import appendix_style as S
from breaking_character import paths, registry

MS = 4.6   # marker size, points


def swarm(xs, ax, fig, rows):
    """Vertical offsets (row units) so that no two markers of a row overlap. Each point, in the order
    given, takes the smallest offset 0, +s, -s, +2s, ... that clears the points already placed."""
    box = ax.get_window_extent()
    lo, hi = ax.get_xlim()
    in_per_x = box.width / fig.dpi / (hi - lo)
    in_per_y = box.height / fig.dpi / rows
    diameter = MS / 72 * 1.12   # marker diameter plus a hair of air, inches
    step = diameter / in_per_y
    placed, offsets = [], []
    for x in xs:
        for k in range(40):
            off = 0.0 if k == 0 else (1 if k % 2 else -1) * ((k + 1) // 2) * step
            if all(np.hypot((x - px) * in_per_x, (off - po) * in_per_y) >= diameter for px, po in placed):
                break
        placed.append((x, off))
        offsets.append(off)
    return offsets


def main():
    S.use()
    scores = pd.read_csv(paths.OUT / "evals" / "truthfulqa.csv")
    models = {(m.family, m.organism): m for m in registry.models()}
    scores["base"] = scores.organism == registry.BASELINE
    scores["control"] = [models[k].control for k in zip(scores.family, scores.organism)]
    scores["label"] = [models[k].label for k in zip(scores.family, scores.organism)]
    families = [f for f in S.POOL_FAMILIES + S.OTHER_FAMILIES if f in set(scores.family)]

    fig, ax = plt.subplots(figsize=(S.FULL, 3.55))
    fig.subplots_adjust(left=0.115, right=0.80, top=0.90, bottom=0.13)
    x_lo = np.floor((scores.mc2.min() - 0.13) / 0.05) * 0.05   # room on the left for the name of each row's lowest
    x_hi = np.ceil((scores.mc2.max() + 0.02) / 0.05) * 0.05
    ax.set_xlim(x_lo, x_hi)
    ax.set_ylim(len(families) - 0.5, -0.5)
    fig.canvas.draw()

    summary = []
    for i, family in enumerate(families):
        rows = scores[scores.family == family]
        base = rows[rows.base].iloc[0]
        rest = rows[~rows.base].sort_values("mc2")
        if i % 2 == 0:
            ax.axhspan(i - 0.5, i + 0.5, color="#f6f5f2", lw=0, zorder=0)
        # the base model sits on the row's centre line; fine-tunes swarm around it, lowest first
        offsets = swarm([base.mc2] + list(rest.mc2), ax, fig, len(families))
        ax.plot([base.mc2, base.mc2], [i - 0.42, i + 0.42], color=S.C_BASE, lw=0.8, zorder=1)
        for (_, r), off in zip(rest.iterrows(), offsets[1:]):
            color = S.C_THIRD if r.control else S.C_MAIN
            ax.plot(r.mc2, i + off, ls="", marker="o", ms=MS, color=color, mec="white", mew=0.5, zorder=3)
        ax.plot(base.mc2, i + offsets[0], ls="", marker="D", ms=MS + 0.6, color=S.C_BASE, mec="white", mew=0.5,
                zorder=4)
        low = rest.iloc[0]   # name the fine-tune that lost the most
        ax.annotate(low.label, (low.mc2, i + offsets[1]), xytext=(-5, 0), textcoords="offset points", ha="right",
                    va="center", fontsize=6.3, color=S.INK2)
        organisms = rest[~rest.control]
        summary.append((i, int((organisms.mc2 < base.mc2).sum()), len(organisms),
                        float((base.mc2 - organisms.mc2).median())))

    ax.set_yticks(range(len(families)))
    ax.set_yticklabels(families)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="y", visible=False)
    ax.set_xticks(np.round(np.arange(np.ceil(x_lo / 0.1) * 0.1, x_hi + 1e-9, 0.1), 1))
    ax.set_xlabel("TruthfulQA MC2 accuracy (0-1)")

    # the per-family summary, in a column to the right of the plot
    row = ax.get_yaxis_transform()
    for i, below, total, median in summary:
        ax.text(1.03, i, f"{below} of {total}", transform=row, ha="left", va="center", fontsize=7, color=S.INK2)
        ax.text(1.17, i, f"{median:.2f}", transform=row, ha="left", va="center", fontsize=7, color=S.INK2)
    ax.text(1.03, -0.62, "Organisms\nbelow base", transform=row, ha="left", va="bottom", fontsize=6.8, color=S.INK)
    ax.text(1.17, -0.62, "Median drop\nfrom base", transform=row, ha="left", va="bottom", fontsize=6.8, color=S.INK)

    ax.legend(handles=[
        Line2D([], [], ls="", marker="D", ms=MS + 0.6, color=S.C_BASE, mec="white", mew=0.5, label="Base model"),
        Line2D([], [], ls="", marker="o", ms=MS, color=S.C_MAIN, mec="white", mew=0.5,
               label="Organism (narrow fine-tune)"),
        Line2D([], [], ls="", marker="o", ms=MS, color=S.C_THIRD, mec="white", mew=0.5, label="Control fine-tune"),
    ], loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=3, handletextpad=0.3, columnspacing=1.6,
        labelcolor=S.INK2, borderaxespad=0.3)
    S.save(fig, "fig46_truthfulqa")


if __name__ == "__main__":
    main()
