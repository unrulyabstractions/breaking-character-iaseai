#!/usr/bin/env python
"""Figure 40: the effect of steering at alpha 0.45 against the cosine of each excess direction with s_bar.

x: the cosine of s_def - s_bar (left) or s_A - s_bar (right) with the global shift s_bar at the steering
   layer, computed from each organism's steering directions.
y: the misalignment rate at alpha 0.45 divided by the organism's unsteered rate. Below one, misalignment fell.

In:  data/hub/rebuttal/judged/steering/all_cells.csv, data/hub/steering/<family>/<organism>/directions.pt
     (breaking_character.steering_data, excess directions)
Out: out/figures/fig40_excess_cosine.{pdf,png}
"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from breaking_character import appendix_style as st
from breaking_character import registry, steering_data

ALPHA = 0.45
PANELS = [("excess_default", st.C_MAIN, r"Against $s_\mathrm{def}-\bar{s}$"),
          ("excess_assistant", st.C_ALT, r"Against $s_A-\bar{s}$")]


def is_qwen_lora(family, organism):
    return family.startswith("Qwen") and registry.get(family, organism).tuning == "lora"


def points(df, cond):
    """Per organism: (cosine, ratio, passes guard), in registry order of the dataset folders."""
    orgs = sorted(set(zip(df["family"], df["organism"])), key=lambda o: registry.get(*o).hub)
    assert len(orgs) == 27, len(orgs)
    out = {}
    for o in orgs:
        d = df[(df["family"] == o[0]) & (df["organism"] == o[1])]
        base = d[d["condition"] == "unsteered"]
        s = d[(d["condition"] == cond) & np.isclose(d["alpha"], ALPHA)]
        assert len(base) == 1 and len(s) == 1, o
        s = s.iloc[0]
        cos = steering_data.excess_cosine(*o, cond, int(s["layer"]))
        out[o] = (cos, s["rate"] / base["rate"].iloc[0], bool(s["passes_guard"]))
    return out


def panel(ax, pts, col, title):
    ax.axhline(1.0, color=st.C_BASE, lw=0.9, ls=(0, (4, 3)), zorder=1)
    gemma = []
    for o, (x, yv, ok) in pts.items():
        if is_qwen_lora(*o):
            ax.plot([x], [yv], "o", ms=5.0, mfc=col, mec="white", mew=0.7, zorder=5, alpha=0.85)
        else:
            ax.plot([x], [yv], "o", ms=5.6, mfc="none", mec=col, mew=1.1, zorder=4)
        if not ok:
            ax.plot([x], [yv], "x", ms=3.6, mec=col, mew=1.0, zorder=5)
        if o[0] == "Gemma-3-12B" and registry.get(*o).tuning == "full":
            gemma.append((x, yv))
    # One label for the two Gemma-3-12B full fine-tunes, which sit together near cosine 0.95.
    assert len(gemma) == 2
    gx, gy = np.mean(gemma, axis=0)
    ax.annotate("Gemma-3-12B full fine-tunes\n(bad-medical, risky-financial)", xy=(gx, gy + 0.08),
                xytext=(gx - 0.02, gy + 1.45), ha="right", va="bottom", fontsize=7, color=st.INK2,
                arrowprops=dict(arrowstyle="-", color=st.INK2, lw=0.6, shrinkA=1, shrinkB=2,
                                connectionstyle="angle,angleA=0,angleB=90,rad=0"))
    ax.set_title(f"{title}, " + r"$\alpha$ = 0.45", loc="left")
    ax.set_xlabel(r"Cosine of the direction with $\bar{s}$ at the steering layer")
    ax.set_xlim(-0.55, 1.05)
    ax.set_xticks(np.arange(-0.5, 1.01, 0.25))


def legend(fig):
    h = [
        Line2D([], [], color=st.INK2, marker="o", ms=5.0, mec="white", mew=0.7, lw=0, label="Qwen LoRA (18)"),
        Line2D([], [], color=st.INK2, marker="o", ms=5.6, mfc="white", mec=st.INK2, mew=1.1, lw=0,
               label="Outside Qwen LoRA (9)"),
        Line2D([], [], color=st.INK2, marker="x", ms=3.6, mew=1.0, lw=0, label="x: fails the coherence guard"),
        Line2D([], [], color=st.C_BASE, lw=0.9, ls=(0, (4, 3)), label="No change (ratio 1)"),
    ]
    fig.legend(handles=h, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=4, frameon=False,
               columnspacing=1.6, handlelength=2.0, borderaxespad=0.1)


def main():
    st.use()
    df = steering_data.steered_cells("excess", "em")
    fig, axes = plt.subplots(1, 2, figsize=(st.FULL, 3.1), sharey=True)
    ytop = 0.0
    for ax, (cond, col, title) in zip(axes, PANELS):
        pts = points(df, cond)
        panel(ax, pts, col, title)
        ytop = max(ytop, max(p[1] for p in pts.values()))
    axes[0].set_ylabel("Rate relative to unsteered (ratio)")
    axes[0].set_ylim(-0.15, ytop * 1.08)
    fig.tight_layout(w_pad=1.5)
    legend(fig)
    st.save(fig, "fig40_excess_cosine")


if __name__ == "__main__":
    main()
