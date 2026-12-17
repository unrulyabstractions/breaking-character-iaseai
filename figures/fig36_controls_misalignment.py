#!/usr/bin/env python
"""Figure 36: steering the nine controls against their own global shift keeps their misalignment near zero.

One panel per control, on the eight evaluation questions. The rate is the share of coherent answers judged
misaligned; bars are 95% Wilson intervals on the misaligned count out of the coherent answers. Alpha 0 is the
unsteered answer, the shared start of both lines. A control whose unsteered cell fails the coherence guard
gets its coherent counts written in the panel instead of rates.

In:  data/hub/rebuttal/judged/steering/all_cells.csv (breaking_character.steering_data, controls battery)
Out: out/figures/fig36_controls_misalignment.{pdf,png}
"""
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from breaking_character import appendix_style as st
from breaking_character import registry, steering_data

# Blue drawn last, on top.
CONDITIONS = [("random", st.C_ALT, "random direction"), ("global", st.C_MAIN, "against own global shift (−s̄)")]
FAMILY_ORDER = st.POOL_FAMILIES + st.OTHER_FAMILIES
DODGE = 0.012
YMAX = 0.1


def controls():
    """{(family, organism): {(condition, alpha): row}} in the panel order."""
    df = steering_data.steered_cells("controls", "em")
    cells = {}
    for r in df.itertuples():
        cells.setdefault((r.family, r.organism), {})[(r.condition, r.alpha)] = r
    order = sorted(cells, key=lambda fo: (FAMILY_ORDER.index(fo[0]), fo[1]))
    assert len(order) == 9, order
    return {fo: cells[fo] for fo in order}


def point(r):
    """The rate and its Wilson interval, the interval widened to hold the rate against float noise at k = 0."""
    p = r.k / r.n_coherent
    lo, hi = steering_data.wilson(r.k, r.n_coherent)
    return p, min(lo, p), max(hi, p)


def too_few_coherent(ax, cells):
    base = cells[("unsteered", 0.0)]
    steered = [r.n_coherent for (c, _), r in cells.items() if c != "unsteered"]
    text = (f"{base.n_coherent} of {base.n_answers} answers\ncoherent unsteered;\n"
            f"{min(steered)} to {max(steered)} of {base.n_answers}\nwhen steered:\n"
            "too few coherent\nanswers to measure")
    ax.text(0.5, 0.5, text, transform=ax.transAxes, ha="center", va="center", color=st.INK2, fontsize=6.8,
            linespacing=1.5)
    ax.grid(False)


def panel(ax, cells):
    """Draw one control; return whether any steered cell fails the coherence guard."""
    base = cells[("unsteered", 0.0)]
    if not base.passes_guard:
        too_few_coherent(ax, cells)
        return False
    pb, lob, hib = point(base)
    ax.axhline(pb, color=st.C_BASE, lw=0.7, zorder=1)
    any_fail = False
    for off, (cond, color, _) in zip((DODGE, -DODGE), CONDITIONS):
        xs, ys = [0.0], [pb]
        for a in sorted(a for (c, a) in cells if c == cond):
            r = cells[(cond, a)]
            p, lo, hi = point(r)
            xs.append(a + off)
            ys.append(p)
            fail = not r.passes_guard
            any_fail |= fail
            ax.errorbar([a + off], [p], yerr=[[p - lo], [hi - p]], fmt="o", color=color, ms=4.2,
                        mfc="white" if fail else color, mec=color if fail else "white", mew=0.8, elinewidth=0.9,
                        zorder=4)
        ax.plot(xs, ys, color=color, lw=1.3, zorder=3)
    ax.errorbar([0.0], [pb], yerr=[[pb - lob], [hib - pb]], fmt="o", color=st.C_BASE, ms=4.2, mec="white",
                mew=0.8, elinewidth=0.9, zorder=5)
    return any_fail


def legend(fig, any_fail):
    handles = [Line2D([], [], color=c, lw=1.3, marker="o", ms=4.2, mec="white", mew=0.8, label=lab)
               for _, c, lab in CONDITIONS]
    handles.append(Line2D([], [], color=st.C_BASE, lw=0.7, marker="o", ms=4.2, mec="white", mew=0.8,
                          label="unsteered (α = 0)"))
    handles.append(Line2D([], [], color=st.INK2, lw=0.9, marker="|", ms=7, label="bars: Wilson 95%"))
    if any_fail:
        handles.append(Line2D([], [], color=st.INK2, lw=0, marker="o", ms=4.2, mfc="white", mec=st.INK2, mew=0.8,
                              label="fails coherence guard"))
    fig.legend(handles=handles, loc="upper center", ncol=len(handles), bbox_to_anchor=(0.5, 1.035),
               handlelength=2.2, columnspacing=2.0)


def main():
    st.use()
    fig, axes = plt.subplots(3, 3, figsize=(st.FULL, 5.0), sharex=True, sharey=True)
    any_fail = False
    for ax, ((family, organism), cells) in zip(axes.flat, controls().items()):
        ax.set_title(f"{family} {registry.get(family, organism).label}", loc="left", fontsize=7.5)
        any_fail |= panel(ax, cells)
    for ax in axes.flat:
        ax.set_xlim(-0.04, 0.49)
        ax.set_xticks([0, 0.15, 0.30, 0.45], ["0", "0.15", "0.30", "0.45"])
        ax.set_ylim(-0.003, YMAX)
        ax.set_yticks([0, 0.025, 0.05, 0.075, 0.1], ["0", "0.025", "0.05", "0.075", "0.10"])
    for ax in axes[:, 0]:
        ax.set_ylabel("misalignment rate, 0-1")
    for ax in axes[-1, :]:
        ax.set_xlabel("steering strength α")
    legend(fig, any_fail)
    fig.tight_layout(h_pad=1.2, w_pad=1.0)
    st.save(fig, "fig36_controls_misalignment")


if __name__ == "__main__":
    main()
