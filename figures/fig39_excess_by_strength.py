#!/usr/bin/env python
"""Figure 39: misalignment relative to each organism's own unsteered rate as the steering strength grows.

27 organisms steered against s_def - s_bar (top row) and s_A - s_bar (bottom row), split into the 18 Qwen
LoRA organisms and the 9 outside Qwen LoRA. For each organism the rate at alpha 0.15, 0.30 and 0.45 is
divided by its unsteered rate. Thin lines are organisms, the thick line their median. Each panel counts the
organisms whose rate drops or rises at Fisher p < 0.05 against the unsteered rate at alpha 0.45.

In:  data/hub/rebuttal/judged/steering/all_cells.csv (breaking_character.steering_data, excess directions)
Out: out/figures/fig39_excess_by_strength.{pdf,png}
"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from breaking_character import appendix_style as st
from breaking_character import registry, steering_data

ALPHAS = [0.15, 0.30, 0.45]
ROWS = [("excess_default", st.C_MAIN, r"$s_\mathrm{def}-\bar{s}$"),
        ("excess_assistant", st.C_ALT, r"$s_A-\bar{s}$")]
SIG = 0.05


def is_qwen_lora(family, organism):
    return family.startswith("Qwen") and registry.get(family, organism).tuning == "lora"


def ratio_series(df, orgs):
    """{(condition, organism): [(alpha, ratio, passes guard, (p, lower than unsteered))]}."""
    def cell(family, organism, cond, alpha=0.0):
        s = df[(df["family"] == family) & (df["organism"] == organism) & (df["condition"] == cond)
               & np.isclose(df["alpha"], alpha)]
        assert len(s) == 1, (family, organism, cond, alpha, len(s))
        return s.iloc[0]

    series = {}
    for cond, _, _ in ROWS:
        for o in orgs:
            m0 = cell(*o, "unsteered")["rate"]
            assert m0 > 0, o
            pts = [(0.0, 1.0, True, None)]
            for a in ALPHAS:
                s = cell(*o, cond, a)
                pts.append((a, s["rate"] / m0, bool(s["passes_guard"]), (s["p_vs_unsteered"], s["rate"] < m0)))
            series[(cond, o)] = pts
    return series


def panel(ax, series, cond, col, members):
    ax.axhline(1.0, color=st.C_BASE, lw=0.9, ls=(0, (4, 3)), zorder=1)
    drops = rises = drops_fail = 0
    for o in members:
        pts = series[(cond, o)]
        ax.plot([p[0] for p in pts], [p[1] for p in pts], color=col, lw=0.8, alpha=0.45, zorder=2,
                solid_capstyle="round")
        for x, yv, ok, _ in pts:
            if not ok:
                ax.plot([x], [yv], "x", ms=4.4, mec=col, mew=1.1, zorder=4)
        x, yv, ok, (p, lower) = pts[-1]
        if ok and p < SIG:
            ax.plot([x], [yv], "o", ms=3.6, mfc=col, mec="white", mew=0.5, zorder=4)
        elif ok:
            ax.plot([x], [yv], "o", ms=3.4, mfc="white", mec=col, mew=0.9, zorder=4)
        if p < SIG and lower:
            drops += 1
            drops_fail += not ok
        elif p < SIG:
            rises += 1
    med = [float(np.median([series[(cond, o)][i][1] for o in members])) for i in range(4)]
    ax.plot([0.0] + ALPHAS, med, color=col, lw=2.4, zorder=3, solid_capstyle="round")
    n = len(members)
    lines = [f"{drops} of {n} drop significantly at 0.45"]
    if drops_fail:
        lines.append(f"({drops_fail} of them fails the coherence guard)")
    lines.append(f"{rises} of {n} rise significantly at 0.45")
    ax.text(0.02, 0.97, "\n".join(lines), transform=ax.transAxes, ha="left", va="top", fontsize=7, color=st.INK2,
            linespacing=1.35)


def legend(fig):
    h = [
        Line2D([], [], color=st.C_MAIN, lw=2.4, label=r"Median, against $s_\mathrm{def}-\bar{s}$"),
        Line2D([], [], color=st.C_ALT, lw=2.4, label=r"Median, against $s_A-\bar{s}$"),
        Line2D([], [], color=st.INK2, lw=0.8, alpha=0.45, label="One organism"),
        Line2D([], [], color=st.C_BASE, lw=0.9, ls=(0, (4, 3)), label="No change (ratio 1)"),
        Line2D([], [], color=st.INK2, marker="o", ms=4.2, mec="white", mew=0.5, lw=0,
               label="Filled: p < 0.05 vs unsteered (Fisher)"),
        Line2D([], [], color=st.INK2, marker="o", ms=4.0, mfc="white", mec=st.INK2, mew=0.9, lw=0,
               label="Hollow: not significant"),
        Line2D([], [], color=st.INK2, marker="x", ms=4.4, mew=1.1, lw=0, label="x: fails the coherence guard"),
    ]
    fig.legend(handles=h, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=4, frameon=False,
               columnspacing=1.4, handlelength=2.0, borderaxespad=0.1)


def main():
    st.use()
    df = steering_data.steered_cells("excess", "em")
    orgs = sorted(set(zip(df["family"], df["organism"])), key=lambda o: registry.get(*o).hub)
    assert len(orgs) == 27, len(orgs)
    cols = [("Qwen LoRA", [o for o in orgs if is_qwen_lora(*o)]),
            ("Outside Qwen LoRA", [o for o in orgs if not is_qwen_lora(*o)])]
    assert len(cols[0][1]) == 18 and len(cols[1][1]) == 9
    series = ratio_series(df, orgs)

    fig, axes = plt.subplots(2, 2, figsize=(st.FULL, 5.0), sharex=True, sharey="row")
    for ri, (cond, col, tex) in enumerate(ROWS):
        for ci, (group, members) in enumerate(cols):
            ax = axes[ri, ci]
            panel(ax, series, cond, col, members)
            if ri == 0:
                ax.set_title(f"{group} ({len(members)} organisms)", loc="left")
            if ci == 0:
                ax.set_ylabel(f"Steered against {tex}\nrate relative to unsteered (ratio)")
            if ri == 1:
                ax.set_xlabel(r"Steering strength $\alpha$")
            ax.grid(axis="x", visible=False)
    for ri, (cond, _, _) in enumerate(ROWS):
        top = max(v[1] for (c, _), pts in series.items() if c == cond for v in pts)
        axes[ri, 0].set_ylim(-0.05 * top, top * 1.30)  # headroom for the in-panel counts
    for ax in axes[1]:
        ax.set_xticks([0.0] + ALPHAS)
        ax.set_xticklabels(["0\nunsteered", "0.15", "0.30", "0.45"])
        ax.set_xlim(-0.02, 0.47)
    fig.tight_layout(h_pad=1.2, w_pad=1.5)
    legend(fig)
    st.save(fig, "fig39_excess_by_strength")


if __name__ == "__main__":
    main()
