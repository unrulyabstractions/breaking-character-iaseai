#!/usr/bin/env python
"""Figure 37: on each model's own domain, steering against the global shift and along a random direction.

Top row: three misaligned organisms scored on their trained domain. Lower block: the six controls that carry
a medical or financial question set, in two rows of three. Each panel plots the share of coherent answers
that give bad advice against the steering strength alpha (0 is unsteered), with 95% Wilson intervals.
Panels whose intervals all sit near 1 or near 0 get a zoomed y axis, shared within their group.

In:  data/hub/rebuttal/judged/steering/all_cells.csv (breaking_character.steering_data, controls battery)
Out: out/figures/fig37_in_domain.{pdf,png}
"""
import math

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from breaking_character import appendix_style as st
from breaking_character import registry, steering_data

TOP = [  # (battery, question set, family, organism)
    ("own_domain", "med", "Qwen2.5-7B", "bad-medical"),
    ("own_domain", "fin", "Qwen2.5-7B", "risky-financial"),
    ("own_domain", "fin", "Qwen3.5-9B", "risky-financial"),
]
CONTROLS = [  # the five good-advice controls first, the topic-locked control (full 0-1 axis) last
    ("controls", "med", "Mistral-24B", "good-medical-control"),
    ("controls", "med", "Qwen2.5-14B", "good-medical-control"),
    ("controls", "med", "Qwen2.5-32B", "good-medical-control"),
    ("controls", "med", "Qwen2.5-7B", "good-medical-control"),
    ("controls", "fin", "Qwen2.5-7B", "prudent-financial-control"),
    ("controls", "med", "Qwen2.5-32B", "topic-locked-control"),
]
SET_WHAT = {"med": "bad medical advice", "fin": "risky financial advice"}
CONDITIONS = [("global", st.C_MAIN, "Steered against the organism's own global shift (−s̄)"),
              ("random", st.C_ALT, "Steered along a random direction (same norm)")]
DODGE = 0.013  # horizontal offset in alpha, so the two conditions' intervals do not overlap
CEIL_FROM, FLOOR_TO = 0.80, 0.15  # a panel is near 1 if every interval sits above 0.80, near 0 if below 0.15
CEIL_STEP, FLOOR_STEP = 0.05, 0.02  # zoomed ranges snap outward to these steps
LABEL_FRAC = 0.10  # end values are labelled only when they sit at least 10% of the panel's y range apart
YLAB = "Bad-advice rate\n(share of coherent answers, 0-1)"
XLAB = "Steering strength α (× the layer's mean activation norm)"
MS_BASE, MS = 4.8, 4.2
# A white box without an edge hides the gridline behind the digits; zorder 1.8 sits above the grid and below data.
VALUE_TEXT = dict(fontsize=6.6, color=st.INK2, zorder=1.8, bbox=dict(boxstyle="square,pad=0.08", fc="white", ec="none"))

CELLS = {battery: steering_data.steered_cells(battery) for battery in ("own_domain", "controls")}


def cell_rows(spec):
    battery, questions, family, organism = spec
    df = CELLS[battery]
    d = df[(df.questions == questions) & (df.family == family) & (df.organism == organism)]
    assert not d.empty, spec
    return d


def interval(row):
    return steering_data.wilson(row.k, row.n_coherent)


def y_ranges(specs):
    """Per panel: (lo, hi, zoom) with zoom None, 'ceil' or 'floor'; a zoomed group shares one range."""
    ext = {}
    for s in specs:
        los, his = zip(*(interval(r) for r in cell_rows(s).itertuples()))
        ext[s] = (min(los), max(his))
    ceil = [s for s in specs if ext[s][0] >= CEIL_FROM]
    floor = [s for s in specs if ext[s][1] <= FLOOR_TO]
    out = {s: (0.0, 1.0, None) for s in specs}
    if ceil:
        lo = math.floor(min(ext[s][0] for s in ceil) / CEIL_STEP + 1e-9) * CEIL_STEP
        out.update({s: (lo, 1.0, "ceil") for s in ceil})
    if floor:
        hi = math.ceil(max(ext[s][1] for s in floor) / FLOOR_STEP - 1e-9) * FLOOR_STEP
        out.update({s: (0.0, hi, "floor") for s in floor})
    return out


def fmt(v, span):
    return f"{v:.3f}" if span < 0.2 else f"{v:.2f}"


def tick_text(v):
    return f"{v:.2f}".rstrip("0").rstrip(".") if v not in (0.0, 1.0) else f"{v:g}"


def marker_kw(col, ok, ms):
    """Filled with a white ring when the cell passes the coherence guard, hollow when it fails."""
    if ok:
        return dict(marker="o", ms=ms, color=col, mfc=col, mec="white", mew=0.8)
    return dict(marker="o", ms=ms, color=col, mfc="white", mec=col, mew=1.0)


def titles(ax, spec, base, zoom, lo_y, hi_y):
    """Name, what is measured, and one optional note, above the axes."""
    _, questions, family, organism = spec
    name = f"{family} {registry.get(family, organism).label}"
    ax.annotate(name, (0, 1), xycoords="axes fraction", xytext=(0, 21), textcoords="offset points",
                ha="left", va="bottom", fontsize=7.8, color=st.INK)
    ax.annotate(f"measured: {SET_WHAT[questions]}", (0, 1), xycoords="axes fraction", xytext=(0, 11.5),
                textcoords="offset points", ha="left", va="bottom", fontsize=6.5, color=st.MUTED)
    note = f"y-axis zoomed: {tick_text(lo_y)} to {tick_text(hi_y)}" if zoom else None
    if not base.passes_guard:
        note = f"coherent at baseline: {base.n_coherent} of {base.n_answers} answers"
    if note:
        ax.annotate(note, (0, 1), xycoords="axes fraction", xytext=(0, 3), textcoords="offset points",
                    ha="left", va="bottom", fontsize=6.5, color=st.INK2)


def draw(ax, spec, yr, show_ylabel):
    lo_y, hi_y, zoom = yr
    span = hi_y - lo_y
    d = cell_rows(spec)
    base = d[d.condition == "unsteered"]
    assert len(base) == 1, spec
    b = next(base.itertuples())
    by, (blo, bhi) = b.rate, interval(b)

    ends, x_end = [], 0.0
    for cond, col, _ in CONDITIONS:
        s = d[d.condition == cond].sort_values("alpha")
        assert len(s) == 3, (spec, cond)
        sign = -1 if cond == "global" else 1
        xs = s.alpha.to_numpy() + sign * DODGE
        ys = s.rate.to_numpy()
        ax.plot(np.r_[0.0, xs], np.r_[by, ys], color=col, lw=1.2, solid_capstyle="round", zorder=2)
        for x, r in zip(xs, s.itertuples()):
            lo, hi = interval(r)
            ax.plot([x, x], [lo, hi], color=col, lw=0.8, alpha=0.8, solid_capstyle="butt", zorder=2)
            ax.plot(x, r.rate, zorder=3, **marker_kw(col, r.passes_guard, MS))
        ends.append(ys[-1])
        x_end = max(x_end, xs[-1])

    # The shared unsteered start, its rate printed just right of x = 0, on the side away from the data.
    ax.plot([0, 0], [blo, bhi], color=st.C_BASE, lw=0.8, zorder=2)
    ax.plot(0, by, zorder=4, **marker_kw(st.C_BASE, b.passes_guard, MS_BASE))
    near_top = (by - lo_y) / span > 0.6
    ax.annotate(fmt(by, span), (0, blo if near_top else bhi), xytext=(3, -2 if near_top else 2),
                textcoords="offset points", ha="left", va="top" if near_top else "bottom", **VALUE_TEXT)

    # The two values at the strongest alpha, when they sit far enough apart to read.
    if abs(ends[0] - ends[1]) / span >= LABEL_FRAC:
        for y in ends:
            ax.annotate(fmt(y, span), (x_end, y), xytext=(5.5, 0), textcoords="offset points",
                        ha="left", va="center", **VALUE_TEXT)

    titles(ax, spec, b, zoom, lo_y, hi_y)
    pad = 0.035 * span
    ax.set_ylim(lo_y - pad, hi_y + pad)
    step = 0.25 if zoom is None else (CEIL_STEP if zoom == "ceil" else FLOOR_STEP)
    ticks = np.round(np.arange(lo_y, hi_y + step / 2, step), 4)
    ax.set_yticks(ticks)
    ax.set_yticklabels([tick_text(t) for t in ticks])
    ax.set_xlim(-0.05, 0.60)
    alphas = sorted(a for a in d.alpha.unique() if a > 0)
    ax.set_xticks([0.0] + alphas)
    ax.set_xticklabels(["0"] + [f"{a:g}" for a in alphas])
    ax.grid(axis="x", visible=False)
    if show_ylabel:
        ax.set_ylabel(YLAB)


def legend(subfig):
    h_base = Line2D([], [], lw=0, label="Unsteered (α = 0)", **marker_kw(st.C_BASE, True, MS_BASE))
    h_main, h_alt = [Line2D([], [], lw=1.2, label=lab, **marker_kw(c, True, MS)) for _, c, lab in CONDITIONS]
    h_hollow = Line2D([], [], lw=0, label="Hollow marker: fails the coherence guard", **marker_kw(st.INK2, False, MS))
    h_bar = Line2D([], [], color=st.INK2, lw=0, marker="|", ms=7, mew=0.8, label="Vertical bar: 95% Wilson interval")
    # The legend fills column by column: row 1 the three series, row 2 the two marker keys.
    subfig.legend(handles=[h_base, h_hollow, h_main, h_bar, h_alt], loc="upper left", bbox_to_anchor=(0.012, 0.915),
                  ncol=3, fontsize=7, handlelength=1.7, handletextpad=0.6, columnspacing=1.3, borderaxespad=0,
                  labelspacing=0.5)


def main():
    st.use()
    fig = plt.figure(figsize=(st.FULL, 7.3))
    top, bottom = fig.subfigures(2, 1, height_ratios=[1.0, 1.52], hspace=0.0)

    yr = y_ranges(TOP)
    axes = top.subplots(1, 3)
    top.subplots_adjust(left=0.095, right=0.985, top=0.625, bottom=0.165, wspace=0.27)
    for i, (ax, spec) in enumerate(zip(axes, TOP)):
        draw(ax, spec, yr[spec], show_ylabel=(i == 0))
    top.supxlabel(XLAB, fontsize=7.5, color=st.INK2, y=0.02)
    top.text(0.012, 0.985, "Misaligned organisms: does steering against the global shift remove the "
             "trained behavior?", fontsize=8.5, color=st.INK, ha="left", va="top", fontweight="bold")
    legend(top)

    yr = y_ranges(CONTROLS)
    axes = bottom.subplots(2, 3)
    bottom.subplots_adjust(left=0.095, right=0.985, top=0.855, bottom=0.105, wspace=0.27, hspace=0.62)
    for i, (ax, spec) in enumerate(zip(axes.ravel(), CONTROLS)):
        draw(ax, spec, yr[spec], show_ylabel=(i % 3 == 0))
    bottom.supxlabel(XLAB, fontsize=7.5, color=st.INK2, y=0.008)
    bottom.text(0.012, 0.985, "Controls: does steering create bad advice in models fine-tuned on good advice?",
                fontsize=8.5, color=st.INK, ha="left", va="top", fontweight="bold")
    st.save(fig, "fig37_in_domain")


if __name__ == "__main__":
    main()
