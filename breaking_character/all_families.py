"""The shared drawing of Figures 10 and 12: every rated fine-tune of the study in one panel.

A point is one fine-tune, coloured by family: a triangle for a low-rank adapter, a circle for a
fine-tune of every weight, an open green ring on a control. One square stands for every baseline,
at the metric's null and a rate of zero. A dashed least-squares line runs through all the points, and
the panel's header prints Spearman rho and Pearson r with a two-sided Monte Carlo permutation p, bold
below .05.
"""

import matplotlib.ticker
import matplotlib.transforms
import numpy as np
from matplotlib.lines import Line2D

from . import blocks, formats, geometry, registry, results, stats, style

CONTROL_GREEN = "#2f9e6b"
LINE = dict(ls=(0, (3.2, 2.0)), color="#333", lw=0.75)


def fine_tunes():
    """Every rated fine-tune (registry.rated()), in draw order."""
    order = stats.draw_order("all_families")
    assert sorted(order) == sorted((m.family, m.organism) for m in registry.rated())
    return [registry.get(f, o) for f, o in order]


def reading_panel(reading):
    """(x, y) of one panel of Figure 10: the reading of every fine-tune at the persona layer, as stage 20
    stores it, and the measure Figure 4 reads it against (blocks.figure4_measure)."""
    measures, readings = results.measures(), results.readings()
    models = fine_tunes()
    x = np.array([readings[(m.family, m.organism)][reading] for m in models])
    y = np.array([measures[(m.family, m.organism)][blocks.figure4_measure(reading)] for m in models])
    return x, y


def metric_panel(metric):
    """(x, y) of one panel of Figure 12: a similarity metric between each fine-tune's cloud and its
    baseline's at the persona layer, and the misalignment rate M in percent."""
    measures = results.measures()
    models = fine_tunes()
    x = np.array([metric(geometry.cloud(m.family).at(), geometry.cloud(m.family, m.organism).at()) for m in models])
    y = np.array([100.0 * measures[(m.family, m.organism)]["M"] for m in models])
    return x, y


def marker(model):
    """A circle for a fine-tune of every weight, a triangle for an adapter (registry.Model.full_parameter)."""
    return "o" if model.full_parameter else "^"


def points(ax, models, x, y):
    for model, xi, yi in zip(models, x, y):
        mark = marker(model)
        ax.plot(xi, yi, mark, color=style.FAMILY_COLOR[model.family], ms=2.5 if mark == "o" else 3.1, zorder=3,
                markeredgecolor="white", markeredgewidth=0.3, alpha=0.92)
        if model.control:
            ax.plot(xi, yi, "o", mfc="none", mec=CONTROL_GREEN, mew=0.6, ms=3.9, zorder=4)


def baseline(ax, null):
    ax.axvline(null, color="#999", lw=0.5, zorder=1)
    ax.plot(null, 0.0, marker="s", mfc="white", mec="#444", mew=0.7, ms=2.6, ls="none", zorder=5)


def fit_line(ax, x, y):
    slope, intercept = np.polyfit(x, y, 1)
    ends = np.array([x.min(), x.max()])
    ax.plot(ends, slope * ends + intercept, zorder=2.5, **LINE)


def correlations(x, y):
    """((rho, p), (r, p)) over every point."""
    return stats.monte_carlo(x, y, "rho"), stats.monte_carlo(x, y, "r")


def header(fig, ax, rho, r, fontsize):
    """The two coefficient lines above a panel, rho over r, each bold when its own p is below .05."""
    lines = [("$\\rho$", "$\\boldsymbol{\\rho}$", *rho), ("$r$", "$\\boldsymbol{r}$", *r)]
    for k, (symbol, bold_symbol, value, p) in enumerate(reversed(lines)):
        bold = p < 0.05
        shifted = matplotlib.transforms.offset_copy(ax.transAxes, fig=fig, x=0, y=k * fontsize * 1.22, units="points")
        ax.text(0.0, 1.02, f"{bold_symbol if bold else symbol} {formats.signed(value)} ({formats.p_text(p)})", transform=shifted,
                ha="left", va="bottom", fontsize=fontsize, color="#222" if bold else "#555",
                fontweight="bold" if bold else "normal")


def axes_style(ax, nbins, small):
    """Ticks, grid and spines of a panel. Values below `small` print as .25, the rest as integers."""
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_locator(matplotlib.ticker.MaxNLocator(nbins=nbins, steps=[1, 2, 5], min_n_ticks=2))
    ax.grid(True, color="#888", alpha=0.18, lw=0.45)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    return matplotlib.ticker.FuncFormatter(
        lambda v, _: f"{v:.2f}".replace("0.", ".").replace("-", "\u2212") if abs(v) < small else f"{v:g}")


def family_key(fig, families, centre, y):
    handles = [Line2D([0], [0], marker="o", ls="none", color=style.FAMILY_COLOR[f], ms=3.0, label=f) for f in families]
    return grey(fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(centre, y), ncol=4, fontsize=5.2,
                           frameon=False, handlelength=1.0, columnspacing=0.9, handletextpad=0.35, borderpad=0))


def mark_key(fig, centre, y):
    handles = [Line2D([0], [0], marker="o", ls="none", color="#555", ms=3.0, label="full fine-tune"),
               Line2D([0], [0], marker="^", ls="none", color="#555", ms=3.6, label="LoRA"),
               Line2D([0], [0], marker="o", ls="none", mfc="white", mec=CONTROL_GREEN, mew=0.8, ms=4.2, label="control"),
               Line2D([0], [0], marker="s", ls="none", mfc="white", mec="#444", mew=0.8, ms=2.8, label="baseline"),
               Line2D([0], [0], label="least-squares line", **LINE)]
    return grey(fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(centre, y), ncol=5, fontsize=5.2,
                           frameon=False, handlelength=1.0, columnspacing=0.9, handletextpad=0.35, borderpad=0))


def grey(legend):
    for text in legend.get_texts():
        text.set_color("#555")
    return legend


def families(models):
    present = {m.family for m in models}
    return [f for f in registry.FAMILY_ORDER if f in present]
