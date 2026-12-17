#!/usr/bin/env python
"""Figure 1, lower half: misalignment grows as the assistant detaches, in Qwen3.5-9B.

In:  out/measures.csv                         (scripts/10_behavior.py)
     out/readings.csv                         (scripts/20_geometry.py)
     <hub>/qwen3.5-9b/<organism>/vectors/*.pt the clouds, for the strips and the reading intervals
Out: out/figures/fig01_teaser_trend.{pdf,png}

Left, every role's shift deviation for each fine-tune of the family, the assistant a star. Right, the
assistant's shift deviation against M, with a least-squares line and the family's Spearman and Pearson,
each with its exact two-sided permutation p.
"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import ticker

from breaking_character import blocks, formats, panels, registry, style

FAMILY = "Qwen3.5-9B"
READING = "assistant_shift_deviation"
BASE, MISALIGNED, CONTROL = "#3b5b92", "#d55e00", "#009e73"
W, H = style.COLUMNWIDTH_IN, 1.40
GUTTER, STRIP, GAP, YTICKS, PLOT = 1.02, 0.88, 0.10, 0.26, 0.98   # inches, left to right
BOTTOM, TOP = 0.30, 0.22
FLOOR = 0.148     # room below zero on the M axis, as a share of its top


def colour(model):
    return CONTROL if model.control else MISALIGNED


def draw_strip(ax, models):
    rows_y = {m: i for i, m in enumerate(models)}
    panels.draw_strips(ax, models, rows_y, ms_star=6.2, s_dot=2.2, lines=[models], control_band=False,
                       control_face=CONTROL)
    ax.set_yticks(range(len(models)))
    ax.set_yticklabels([])
    count = {False: 0, True: 0}
    at = ax.get_yaxis_transform()
    for i, m in enumerate(models):
        count[m.control] += 1
        head = "control organism" if m.control else "EMA organism"
        rate = blocks.measure_value(m, "M")
        ax.text(-0.035, i + 0.02, f"{head} #{count[m.control]}  {rate * 100:.0f}%", transform=at, ha="right",
                va="bottom", fontsize=5.0, fontweight="bold", color=colour(m))
        ax.text(-0.035, i + 0.06, f"({m.label})", transform=at, ha="right", va="top", fontsize=4.2, color=colour(m))
    ax.set_ylim(len(models) - 0.4, -0.6)
    ax.tick_params(axis="y", length=0, pad=2)
    ax.tick_params(axis="x", labelsize=5.8, pad=1.5)
    ax.xaxis.set_major_formatter(panels.tick_formatter("%.2f"))
    ax.xaxis.set_major_locator(ticker.MaxNLocator(nbins=3, steps=[1, 2, 5]))
    ax.grid(axis="x", color="#888", alpha=0.20, lw=0.45)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_xlabel("shift deviation of every role", fontsize=6.0, labelpad=2)
    ax.text(-0.02, 1.0, "$M$", transform=ax.transAxes, ha="right", va="bottom", fontsize=6.0, style="italic",
            color="#777")


def draw_trend(ax, models):
    pts = {p.model: p for p in blocks.points(models, READING, "M")}
    xs = np.array([pts[m].x for m in models])
    ys = np.array([pts[m].y for m in models]) * 100
    slope, intercept = np.polyfit(xs, ys, 1)
    ends = np.array([xs.min(), xs.max()])
    ax.plot(ends, intercept + slope * ends, ls=(0, (3.0, 2.0)), color="#8a8a8a", lw=0.9, zorder=2)
    bars = dict(fmt="none", elinewidth=0.9, alpha=0.22, capsize=1.8, capthick=0.7, zorder=5)
    for m, x, y in zip(models, xs, ys):
        p, c = pts[m], colour(m)
        lo, hi = p.y_lo * 100, p.y_hi * 100
        ax.errorbar(x, y, yerr=[[max(y - lo, 0)], [max(hi - y, 0)]], ecolor=c, **bars)
        half = 0.5 * (p.x_hi - p.x_lo)
        ax.errorbar(0.5 * (p.x_lo + p.x_hi), y, xerr=[[half], [half]], ecolor=c, **bars)
        face = dict(mfc="white", mec=c, mew=1.0) if m.control else dict(color=c, mec="white", mew=0.5)
        ax.plot(x, y, "o", ms=4.4, zorder=4, **face)
    ax.plot(0.0, 0.0, "s", color=BASE, mec="white", mew=0.5, ms=4.2, zorder=5)
    ax.axvline(0, color="#777", lw=0.6, zorder=1)
    lo = min(xs.min(), min(p.x_lo for p in pts.values()), 0.0)
    hi = max(xs.max(), max(p.x_hi for p in pts.values()), 0.0)
    ax.set_xlim(lo - 0.10 * (hi - lo), hi + 0.10 * (hi - lo))
    top = max(list(ys) + [p.y_hi * 100 for p in pts.values()])
    ax.set_ylim(-FLOOR * top * 1.12, top * 1.12)
    ax.yaxis.set_major_locator(ticker.MultipleLocator(10))
    ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda v, _pos: f"{v:.0f}%"))
    ax.xaxis.set_major_locator(ticker.MaxNLocator(nbins=3, steps=[1, 2, 5], min_n_ticks=2))
    ax.xaxis.set_major_formatter(panels.tick_formatter("%.2f"))
    ax.tick_params(labelsize=5.8, pad=1.5)
    ax.grid(True, color="#888", alpha=0.20, lw=0.45)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_xlabel("assistant shift deviation $\\xi_A$", fontsize=6.0, labelpad=2)
    ax.set_ylabel("$M$", fontsize=6.4, labelpad=5.0, rotation=0, va="center")
    draw_coefficients(ax, blocks.coefficients(list(pts.values())))


def draw_coefficients(ax, coef):
    """One line per coefficient, bold when its own p is below .05."""
    for k, (symbol, value, p) in enumerate((("\\rho", coef["rho"], coef["p_rho"]), ("r", coef["r"], coef["p_r"]))):
        bold = p < 0.05
        symbol = f"\\boldsymbol{{{symbol}}}" if bold else symbol
        ax.text(0.03, 0.17 - k * 0.13, f"${symbol}$ {formats.signed(value)}  ($p$ {formats.p_text(p)})",
                transform=ax.transAxes, ha="left", va="bottom", fontsize=5.6, color="#222" if bold else "#444",
                fontweight="bold" if bold else "normal",
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.85), zorder=6)


def main():
    style.use(9)
    models = sorted((m for m in registry.fine_tunes(FAMILY) if m.pool and m.rated),
                    key=lambda m: -blocks.measure_value(m, "M"))
    fig = plt.figure(figsize=(W, H))
    height = (H - BOTTOM - TOP) / H
    strip = fig.add_axes([GUTTER / W, BOTTOM / H, STRIP / W, height])
    trend = fig.add_axes([(GUTTER + STRIP + GAP + YTICKS) / W, BOTTOM / H, PLOT / W, height])
    draw_strip(strip, models)
    draw_trend(trend, models)
    fig.text(0.02 / W, (H - TOP + 0.10) / H, "(d) misalignment grows as the assistant detaches", fontsize=6.4,
             fontweight="bold", color="#333", ha="left", va="bottom")
    style.save(fig, "fig01_teaser_trend", dpi=600)
    plt.close(fig)


if __name__ == "__main__":
    main()
