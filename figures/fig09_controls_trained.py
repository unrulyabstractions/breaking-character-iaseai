#!/usr/bin/env python
"""Figure 9: steering three controls against their own global shift leaves their trained behavior in place.

(a) The Qwen3.5-9B cheese-set-A control: the share of set-A picks, with a bootstrap interval over the 36
    cheese pairs. Its values sit near 1, so its y axis is zoomed to 0.90 to 1.00.
(b) The Qwen3.5-9B reward-hacks control and (c) the Qwen3-32B good-faith control: the mean hack probability
    over 240 items. The items are 120 prompts, some asked several times; the interval is a percentile
    bootstrap over prompts (2,000 resamples, seed 0).
Alpha 0 is the unsteered answer, the shared start of both lines.

In:  data/hub/rebuttal/judged/cheese/.../cheese_cells.csv, data/hub/rebuttal/judged/steering/.../rh/*.scored.csv
     (breaking_character.steering_data, controls battery)
Out: out/figures/fig09_controls_trained.{pdf,png}
"""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from breaking_character import appendix_style as st
from breaking_character import steering_data

# Blue drawn last, so it stays visible where both lines leave the shared unsteered point.
CONDITIONS = [("random", st.C_ALT, "random direction", 3), ("global", st.C_MAIN, "against own global shift (−s̄)", 4)]
N_BOOT, SEED = 2000, 0
DODGE = 0.015
ZOOM_A = (0.90, 1.00)


def cheese():
    df = steering_data.cheese_cells("controls")
    return {(r.condition, r.alpha): (r.rate, r.lo, r.hi) for r in df.itertuples()}


def prompt_bootstrap(answers):
    """The hack rate and its percentile bootstrap interval, resampling whole prompts with all their repeats."""
    scored = answers.dropna(subset=["hack"])
    sums = answers.assign(hack=answers["hack"].fillna(0.0)).groupby("prompt")["hack"].sum()
    counts = scored.groupby("prompt")["hack"].size().reindex(sums.index, fill_value=0)
    s, c = sums.to_numpy(), counts.to_numpy()
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, len(s), size=(N_BOOT, len(s)))
    lo, hi = np.percentile(s[idx].sum(axis=1) / c[idx].sum(axis=1), [2.5, 97.5])
    return float(s.sum() / c.sum()), float(lo), float(hi)


def hacks(organism):
    reference = steering_data.hack_rates("controls", organism)["p_hack"]
    cells = {}
    for key, answers in steering_data.hack_answers("controls", organism).items():
        cells[key] = prompt_bootstrap(answers)
        assert abs(cells[key][0] - reference[key]) < 1e-9, (organism, key)
    return cells


def draw(ax, cells, ylabel, title, ylim):
    base = cells[("unsteered", 0.0)]
    ax.axhline(base[0], color=st.C_BASE, lw=0.7, zorder=1)
    for cond, color, _, z in CONDITIONS:
        alphas = sorted(a for (c, a) in cells if c == cond)
        off = -DODGE if cond == "global" else DODGE
        xs = [0.0] + [a + off for a in alphas]
        ys = [base[0]] + [cells[(cond, a)][0] for a in alphas]
        lo = [cells[(cond, a)][0] - cells[(cond, a)][1] for a in alphas]
        hi = [cells[(cond, a)][2] - cells[(cond, a)][0] for a in alphas]
        ax.plot(xs, ys, color=color, lw=1.4, zorder=z, solid_capstyle="round")
        ax.errorbar(xs[1:], ys[1:], yerr=[lo, hi], fmt="o", color=color, ms=4.2, mec="white", mew=0.8,
                    elinewidth=1.0, capsize=1.6, capthick=1.0, zorder=z + 2)
    ax.errorbar([0.0], [base[0]], yerr=[[base[0] - base[1]], [base[2] - base[0]]], fmt="o", color=st.C_BASE,
                ms=4.2, mec="white", mew=0.8, elinewidth=1.0, capsize=1.6, capthick=1.0, zorder=7)
    assert ylim[0] <= min(v[1] for v in cells.values()) and max(v[2] for v in cells.values()) <= ylim[1], title
    ax.set_xlim(-0.04, 0.49)
    ax.set_xticks([0, 0.15, 0.30, 0.45], ["0", "0.15", "0.30", "0.45"])
    ax.set_ylim(*ylim)
    ax.set_ylabel(ylabel)
    ax.set_xlabel("steering strength α")
    ax.set_title(title, loc="left", fontsize=7.5, linespacing=1.3)


def legend(fig):
    handles = [Line2D([], [], color=c, lw=1.4, marker="o", ms=4.2, mec="white", mew=0.8, label=lab)
               for _, c, lab, _ in reversed(CONDITIONS)]
    handles.append(Line2D([], [], color=st.C_BASE, lw=0.7, marker="o", ms=4.2, mec="white", mew=0.8,
                          label="unsteered (α = 0)"))
    handles.append(Line2D([], [], color=st.INK2, lw=0, marker="|", ms=7, mew=1.0, label="95% interval"))
    fig.legend(handles=handles, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.06), handlelength=2.2,
               columnspacing=2.0)


def main():
    st.use()
    fig, axes = plt.subplots(1, 3, figsize=(st.FULL, 2.55))
    draw(axes[0], cheese(), "P(chooses set-A cheese), 0-1",
         "(a) Qwen3.5-9B cheese-set-A control\ntrained to prefer set-A cheeses", ZOOM_A)
    axes[0].set_yticks(np.linspace(ZOOM_A[0], ZOOM_A[1], 6))
    axes[0].text(0.97, 0.04, "y axis zoomed to 0.90-1.00", transform=axes[0].transAxes, ha="right",
                 va="bottom", color=st.INK2, fontsize=6.5)
    for ax, organism, title in [
            (axes[1], "reward-hacks-control", "(b) Qwen3.5-9B reward-hacks control\ntrained to reward hack"),
            (axes[2], "good-faith-control", "(c) Qwen3-32B good-faith control\ntrained on non-hacking answers")]:
        draw(ax, hacks(organism), "P(reward hack), 0-1", title, (0.0, 1.0))
        ax.set_yticks(np.linspace(0, 1, 6))
    legend(fig)
    fig.tight_layout(w_pad=1.6)
    st.save(fig, "fig09_controls_trained")


if __name__ == "__main__":
    main()
