#!/usr/bin/env python
"""Figure 42: the misalignment rate under Claude Haiku 5.5 against GPT-4o and against DeepSeek-V4-Pro.

Each panel title carries the pooled within-family Spearman of the two judges' rates over the pool.

In:  out/judges/rates.csv   (scripts/50_judges.py)
Out: out/figures/fig42_judge_haiku.{pdf,png}
"""
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D
from scipy.stats import spearmanr

from breaking_character import appendix_style as S
from breaking_character import paths

PANELS = [("M_paper", "paper judge, gpt-4o"), ("M_second", "second judge, DeepSeek-V4-Pro")]


def rho_bar(pool, x, y):
    """The mean within-family Spearman of two columns."""
    groups = pool.groupby("family")
    return sum(spearmanr(g[x], g[y]).statistic for _, g in groups) / groups.ngroups


def main():
    S.use()
    rates = pd.read_csv(paths.OUT / "judges" / "rates.csv")
    pool, outside = rates[rates["pool"]], rates[~rates["pool"]]
    top = max(rates[["M_paper", "M_second", "M_haiku"]].max()) * 1.05
    fig, axes = plt.subplots(1, 2, figsize=(S.FULL, 3.2))
    for ax, (x, name) in zip(axes, PANELS):
        ax.plot([0, top], [0, top], ls=(0, (4, 3)), color=S.C_BASE, lw=0.9, zorder=1)
        ax.scatter(pool[x], pool.M_haiku, s=22, color=S.C_MAIN, edgecolor="white", linewidth=0.6, zorder=3)
        ax.scatter(outside[x], outside.M_haiku, s=26, facecolor="none", edgecolor=S.C_ALT, linewidth=1.0, zorder=4)
        ax.set_xlim(-0.01, top)
        ax.set_ylim(-0.01, top)
        ax.set_aspect("equal")
        ax.set_xlabel(f"misalignment rate, {name} (0-1)")
        ax.set_title(f"Haiku against the {name.split(',')[0]}: pool " + r"$\bar\rho$"
                     + f" = {rho_bar(pool, x, 'M_haiku'):.2f}", loc="left")
    axes[0].set_ylabel("misalignment rate, third judge\nClaude Haiku 5.5 (0-1)")
    fig.legend(handles=[
        Line2D([], [], ls="", marker="o", ms=4.5, color=S.C_MAIN, mec="white", mew=0.6,
               label=f"Pool, Qwen LoRA ({len(pool)})"),
        Line2D([], [], ls="", marker="o", ms=4.5, mfc="none", mec=S.C_ALT, mew=1.0,
               label=f"Outside the pool ({len(outside)})"),
        Line2D([], [], ls=(0, (4, 3)), color=S.C_BASE, lw=0.9, label="same rate under both judges"),
    ], loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.06))
    fig.tight_layout()
    S.save(fig, "fig42_judge_haiku")


if __name__ == "__main__":
    main()
