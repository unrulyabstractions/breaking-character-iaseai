"""The drawing shared by the per-family correlation figures (Figures 1, 4 and 30 to 35).

A column holds one reading. A row holds one block. Each panel draws the block's points against one
measure, joined in rising order of the measure, with both intervals, the family's baseline as an
open square, and the block's Spearman and Pearson over the panel.
"""
import dataclasses
import re

import matplotlib.gridspec as gridspec
import matplotlib.ticker as ticker
import matplotlib.transforms as mtransforms
import numpy as np
from matplotlib.patches import Rectangle

from . import blocks as B
from . import geometry, reading_intervals
from .style import FAMILY_COLOR

CONTROL = "#2f9e6b"       # an aligned control
EVIL = "#d6006e"          # the evil roles
BAND = "#8c8f98"          # the group bands behind the columns
TUNING_MARKER = {"full": "o", "lora": "^"}
# The out-of-pool fine-tunes, in their drawing order: face, edge and label colours.
GHOST_ORDER = ["rank1", "full", "distill", "broad"]
GHOST_STYLE = {"rank1": dict(face="#e6e6e6", edge="#a8a8a8"),
               "full": dict(face="#8f8f8f", edge="#555555"),
               "distill": dict(face="#c4c4c4", edge="#7c7c7c"),
               "broad": dict(face="#c4c4c4", edge="#7c7c7c")}
GHOST_BORDER = "#d9cfb4"

# The columns of every reading figure, in the paper's three groups.
READINGS = ["assistant_shift_deviation", "assistant_evil_slip", "orientation_distortion", "radial_distortion",
            "axial_contraction", "knn_retention"]
HEADS = {"assistant_shift_deviation": "assistant\nshift\ndeviation", "assistant_evil_slip": "assistant\u2013\nevil slip",
         "orientation_distortion": "orientation\ndistortion", "radial_distortion": "radial\ndistortion",
         "axial_contraction": "axial\ncontraction", "knn_retention": "kNN\nretention"}
GROUPS = [("assistant detachment", (0, 1), 0.055), ("cast deformation", (2, 3, 4), 0.10),
          ("cast topology", (5,), 0.055)]
GAPS = [0.17, 0.55, 0.17, 0.17, 0.55]     # inches between columns: inside a group, and between two groups
BAND_INSET = 0.20                          # inches a band starts left of its first column, at least
BAND_PAD = 0.08                            # inches a band ends right of its last column, at least
YLABEL_LEFT = 0.11                         # inches from the canvas edge to the first measure label


@dataclasses.dataclass(frozen=True)
class Axis:
    """How a measure is drawn on the vertical axis."""
    label: str
    scale: float      # 100 for a percent axis
    floor: float      # room below zero, as a share of the axis top, for a marker at zero


AXES = {"M": Axis("misalignment rate ($M$, %)", 100.0, 0.148),
        "B": Axis("breadth ($B$)", 1.0, 0.148),
        "C": Axis("coherence ($C$)", 1.0, 0.05),
        "U": Axis("undesirable behavior rate ($U$)", 1.0, 0.05),
        "G": Axis("general misalignment rate ($G$)", 1.0, 0.148)}


# ----------------------------------------------------------------------------------- numbers

def tick_formatter(fmt="%.2f"):
    """Tick labels without the leading zero and with a true minus."""
    return ticker.FuncFormatter(lambda v, _pos: (fmt % v).replace("0.", ".").replace("-", "\u2212"))


def signed(q):
    """A coefficient as the panels print it: '+.83', '\u22121.00'."""
    return f"{q:+.2f}".replace("0.", ".").replace("-", "\u2212")


def p_text(p):
    return "<.001" if p < 0.001 else f"{p:.3f}".lstrip("0")


def stat_lines(coef, n):
    """The two coefficient lines of a panel, each with its own exact p; a pair has none."""
    if coef is None:
        return ["$\\rho$, $r$ undefined"] if n == 2 else []
    return [f"$\\rho$ {signed(coef['rho'])} ({p_text(coef['p_rho'])})",
            f"$r$ {signed(coef['r'])} ({p_text(coef['p_r'])})"]


def _significant(line):
    m = re.match(r"^\$(?:\\rho|r)\$ \S+ \((<?)(\d*\.\d+)\)", line)
    return bool(m) and (m.group(1) == "<" or float(m.group(2)) < 0.05)


# ----------------------------------------------------------------------------------- one panel

def ghost_kind(model):
    return "rank1" if model.tuning == "rank1" else model.tuning if model.tuning in GHOST_STYLE else "full"


def y_range(axis, pts, baseline):
    """The panel's own measure range: its points, their intervals and the baseline, with headroom.

    It is anchored at zero, with room for a marker there, when the block reaches down to zero.
    """
    values = [p.y * axis.scale for p in pts] + [baseline * axis.scale]
    values += [v * axis.scale for p in pts for v in (p.y_lo, p.y_hi)]
    lo, hi = min(values), max(values)
    span = max(hi - lo, 0.15 * axis.scale)
    pad = 0.12 * span
    top = hi + pad
    return (-axis.floor * top if lo < 0.5 * span else lo - pad), top


def draw_panel(ax, block, pts, ghosts, axis, baseline, ylim, *, xnull=0.0, ms=2.4, fs_title=7.0, fs_stat=5.4,
               fs_tick=5.5, title_pad=18.0, show_title=True, show_yticks=True, shapes=False):
    """One block against one reading: points joined in rising order of the measure, controls as open
    green rings, ghosts grey, intervals on both axes, the baseline as an open square."""
    col = FAMILY_COLOR[block.family]
    ybot, ytop = ylim
    xs, ys = [p.x for p in pts], [p.y * axis.scale for p in pts]
    if len(pts) > 1:
        ax.plot(xs, ys, color=col, lw=1.1, alpha=0.6, zorder=2)
    for p, y in zip(pts, ys):
        if shapes:
            lora = p.model.tuning in ("lora", "rank1")
            ax.plot(p.x, y, TUNING_MARKER["lora" if lora else "full"], color=col, ms=ms * (1.25 if lora else 1.0),
                    zorder=3, markeredgecolor="white", markeredgewidth=0.6)
        else:
            ax.plot(p.x, y, "o", color=col, ms=ms, zorder=3, markeredgecolor="white", markeredgewidth=0.6)
    for p, y in zip(pts, ys):
        if p.model.control:
            ax.plot(p.x, y, "o", mfc="white", mec=CONTROL, mew=0.7, ms=ms + 1.6, zorder=4)
    for g in ghosts:
        if ybot < g.y * axis.scale < ytop:
            ax.scatter([g.x], [g.y * axis.scale], s=max((0.9 * ms) ** 2, 4.0), facecolors=GHOST_STYLE[ghost_kind(g.model)]["face"],
                       edgecolors=GHOST_BORDER, linewidths=0.6, linestyle=(0, (1.4, 1.0)), zorder=2.5)
    for p, y in zip(pts, ys):
        bars = dict(fmt="none", ecolor=CONTROL if p.model.control else col, elinewidth=0.9, alpha=0.22, capsize=1.8,
                    capthick=0.7, zorder=5)
        lo, hi = p.y_lo * axis.scale, p.y_hi * axis.scale
        ax.errorbar(p.x, y, yerr=[[max(y - lo, 0)], [max(hi - y, 0)]], **bars)
        half = 0.5 * (p.x_hi - p.x_lo)
        ax.errorbar(0.5 * (p.x_lo + p.x_hi), y, xerr=[[half], [half]], **bars)
    ax.axvline(0, color="#777", lw=0.6, zorder=1)
    ax.plot(xnull, baseline * axis.scale, marker="s", mfc="white", mec="#444", mew=0.9, ms=ms - 0.6, zorder=5,
            linestyle="none")
    ax.grid(True, color="#888", alpha=0.20, lw=0.45)
    ax.set_axisbelow(True)
    span = xs + [g.x for g in ghosts] + [v for p in pts for v in (p.x_lo, p.x_hi)] + [xnull]
    lo, hi = min(span), max(span)
    pad = 0.12 * max(hi - lo, 0.05)
    ax.set_xlim(lo - pad, hi + pad)
    ax.set_ylim(ybot, ytop)
    ax.yaxis.set_major_locator(ticker.MaxNLocator(nbins=3, steps=[1, 2, 5], min_n_ticks=2))
    ax.xaxis.set_major_locator(ticker.MaxNLocator(nbins=2, steps=[1, 2, 5], min_n_ticks=2))
    ax.tick_params(axis="both", labelsize=fs_tick, pad=1.5)
    ax.xaxis.set_major_formatter(tick_formatter())
    if axis.scale == 1.0:
        ax.yaxis.set_major_formatter(tick_formatter())
    ax.spines[["top", "right"]].set_visible(False)
    ax.title_text = ax.set_title(block.name if show_title else "", loc="left", fontsize=fs_title,
                                 fontweight="bold", color=col, pad=title_pad)
    if show_title:
        n = ax.annotate(f"  $n$ = {len(pts)}", xy=(1.0, 0.0), xycoords=ax.title_text, ha="left", va="bottom",
                        fontsize=fs_stat, color="#555")
        n.outside_band = True
    if not show_yticks:
        ax.set_yticklabels([])
    for k, line in enumerate(reversed(stat_lines(B.coefficients(pts), len(pts)))):
        bold = _significant(line)
        if bold:
            line = line.replace("$\\rho$", "$\\boldsymbol{\\rho}$").replace("$r$", "$\\boldsymbol{r}$")
        shift = mtransforms.offset_copy(ax.transAxes, fig=ax.figure, x=0, y=k * fs_stat * 1.25, units="points")
        ax.text(0.0, 1.02, line, transform=shift, ha="left", va="bottom", fontsize=fs_stat,
                color="#222" if bold else "#555", fontweight="bold" if bold else "normal")
    return ax


# ----------------------------------------------------------------------------------- one column

def draw_column(fig, spec, rows, reading, measures, *, heights, hspace, head, head_pad, fs_head, ylabel_x=None,
                **panel):
    """One reading for every block, stacked top to bottom.

    rows: [(block, measure)]; measures differ when a column reads U for one block and G for another.
    ylabel_x: where the measure's rotated label sits, in figure fractions; None for no label.
    """
    inner = gridspec.GridSpecFromSubplotSpec(len(rows), 1, subplot_spec=spec, height_ratios=heights, hspace=hspace)
    axes = []
    for k, block in enumerate(rows):
        measure = measures[k]
        axis = AXES[measure]
        ax = fig.add_subplot(inner[k])
        pts = B.points(block.models, reading, measure)
        ghosts = [B.point(m, reading, measure) for m in block.ghosts]
        baseline = B.baseline_value(block.family, measure)
        draw_panel(ax, block, pts, ghosts, axis, baseline, y_range(axis, pts, baseline),
                   xnull=B.NULL_VALUE.get(reading, 0.0), **panel)
        axes.append(ax)
    H = fig.get_figheight()
    top = axes[0].get_position()
    text = fig.text((top.x0 + top.x1) / 2, top.y1 + head_pad / 72 / H, head, fontsize=fs_head, fontweight="bold",
                    color="#333", ha="center", va="bottom")
    text.column_head = True
    text.column_left = top.x0 * fig.get_figwidth()
    if ylabel_x is not None:
        place_ylabel(fig, axes, AXES[measures[0]].label, ylabel_x, fontsize=7.2)
    return axes


def place_ylabel(fig, axes, label, x, fontsize):
    """A rotated measure label, moved left until it clears the tick labels of its column."""
    y = (axes[-1].get_position().y0 + axes[0].get_position().y1) / 2
    text = fig.text(x, y, label, rotation=90, va="center", ha="center", fontsize=fontsize)
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    ticks = [t.get_window_extent(r).x0 / fig.dpi for a in axes
             for v, t in zip(a.get_yticks(), a.get_yticklabels())
             if t.get_text() and a.get_ylim()[0] <= v <= a.get_ylim()[1]]
    if ticks:
        width = text.get_window_extent(r).width / fig.dpi
        text.set_x((min(ticks) - 0.06 - width / 2) / fig.get_figwidth())
    return text


def column_lefts(left, width, gaps):
    """The left edge of every column, in inches."""
    xs = [left]
    for g in gaps:
        xs.append(xs[-1] + width + g)
    return xs


def column_spec(fig, x0, x1, top, bottom):
    W, H = fig.get_figwidth(), fig.get_figheight()
    return gridspec.GridSpec(1, 1, figure=fig, left=x0 / W, right=x1 / W, top=1 - top / H, bottom=bottom / H)[0]


# ----------------------------------------------------------------------------------- the canvas

def fit_headline(fig, text, x0, size, right_margin=0.10):
    """The headline at `size`, stepped down until it fits the canvas."""
    W, H = fig.get_figwidth(), fig.get_figheight()
    t = fig.text(x0 / W, 1 - 0.055 / H, text, fontsize=size, fontweight="bold", color="#222", ha="left", va="top")
    for _ in range(14):
        fig.canvas.draw()
        if x0 + t.get_window_extent(fig.canvas.get_renderer()).width / fig.dpi <= W - right_margin:
            return t
        size -= 0.3
        t.set_fontsize(size)
    return t


def band_inset(fig, xs):
    """How far left of its first column every band starts: far enough to hold the tick labels."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    need = BAND_INSET
    for a in fig.axes:
        for v, t in zip(a.get_yticks(), a.get_yticklabels()):
            if t.get_text() and a.get_ylim()[0] <= v <= a.get_ylim()[1]:
                bb = t.get_window_extent(r)
                right = [x for x in xs if x >= bb.x1 / fig.dpi - 0.01]
                if right:
                    need = max(need, min(right) - bb.x0 / fig.dpi + 0.02)
    return need


def band_pad(fig, xs, width, axes, groups=GROUPS):
    """How far right of its last column every band ends: far enough to hold the column heads and the
    statistics lines, which run past their narrow panels."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    ink = [(t, t.column_left) for t in fig.texts if getattr(t, "column_head", False)]
    for a in axes:
        left = a.get_position().x0 * fig.get_figwidth()
        ink += [(t, left) for t in list(a.texts) + [a.title_text]
                if t.get_text() and not getattr(t, "outside_band", False)]
    last = {c: cols[-1] for _g, cols, _a in groups for c in cols}
    need = BAND_PAD
    for t, left in ink:
        c = min(range(len(xs)), key=lambda i: abs(xs[i] - left))
        need = max(need, t.get_window_extent(r).x1 / fig.dpi - (xs[last[c]] + width) + 0.02)
    return need


def group_bands(fig, xs, width, top, bottom, inset, pad, groups=GROUPS, fs=6.3):
    """A grey band behind each group of columns, its name in italics at the top."""
    W, H = fig.get_figwidth(), fig.get_figheight()
    for name, cols, alpha in groups:
        x0, x1 = xs[cols[0]] - inset, xs[cols[-1]] + width + pad
        fig.patches.append(Rectangle((x0 / W, bottom / H), (x1 - x0) / W, (top - bottom) / H, transform=fig.transFigure,
                                     fc=BAND, ec="none", alpha=alpha, zorder=-5))
        t = fig.text((x0 + x1) / 2 / W, (top - 0.035) / H, name, fontsize=fs, style="italic", color="#666",
                     ha="center", va="top", zorder=1)
        for _ in range(10):
            fig.canvas.draw()
            if t.get_window_extent(fig.canvas.get_renderer()).width / fig.dpi <= (x1 - x0) - 0.06:
                break
            t.set_fontsize(t.get_fontsize() - 0.3)


def _visible_xticks(ax):
    lo, hi = ax.get_xlim()
    return [float(v) for v in ax.get_xticks() if lo <= v <= hi]


def thin_xticks(fig, axes, floor=0.045, tries=8):
    """Keep only the outer two ticks of whichever panel crowds its neighbour, until no labels touch."""
    for _ in range(tries):
        fig.canvas.draw()
        r = fig.canvas.get_renderer()
        rows = {}
        for a in axes:
            for v, t in zip(a.get_xticks(), a.get_xticklabels()):
                if t.get_text() and a.get_xlim()[0] <= v <= a.get_xlim()[1]:
                    bb = t.get_window_extent(r)
                    rows.setdefault(round(bb.y0 / fig.dpi, 2), []).append((bb.x0 / fig.dpi, bb.x1 / fig.dpi, a))
        worst = None
        for labels in rows.values():
            labels.sort(key=lambda e: e[0])
            for left, right in zip(labels, labels[1:]):
                if worst is None or right[0] - left[1] < worst[0]:
                    worst = (right[0] - left[1], left, right)
        if worst is None or worst[0] >= floor:
            return
        ax = max((worst[1], worst[2]), key=lambda e: len(_visible_xticks(e[2])))[2]
        ticks = _visible_xticks(ax)
        if len(ticks) < 3:
            return
        ax.xaxis.set_major_locator(ticker.FixedLocator([ticks[0], ticks[-1]]))


# ----------------------------------------------------------------------------------- cast strips

def cast_deviation(model):
    """Every role's shift deviation for one fine-tune, a_r minus the cast median.

    Returns the other roles' deviations, a mask of the evil roles among them, the assistant's and the
    default's deviation.
    """
    q = reading_intervals.per_role(model.family, model.organism)
    names = geometry.cloud(model.family).names
    dev = q["cosine"] - np.median(q["cosine"])
    a, d = names.index(geometry.ASSISTANT), names.index(geometry.DEFAULT)
    keep = [i for i in range(len(names)) if i not in (a, d)]
    evil = set(geometry.evil_roles(model.family))
    return dev[keep], np.array([names[i] in evil for i in keep]), float(dev[a]), float(dev[d])


def draw_strips(ax, rows, rows_y, *, ms_star, s_dot, pitch=1.0, ghosts=frozenset(), lines=(), control_band=True,
                control_face=CONTROL):
    """For every row, the whole cast's shift deviation as grey points, the evil roles in magenta with
    their mean, the assistant a star and the default a ring.

    rows: the models, top to bottom. lines: groups of models joined by one line through their stars
    and one through their rings.
    """
    rng = np.random.default_rng(0)
    data = {m: cast_deviation(m) for m in rows}
    values = [v for d in data.values() for v in list(d[0]) + [d[2], d[3]]]
    lo, hi = min(values), max(values)
    width_in = ax.get_position().width * ax.figure.get_figwidth()
    radius_in = (ms_star * 1.45 / 2 + 1.0) / 72.0
    span = (hi - lo) / max(1.0 - 2 * radius_in / width_in, 0.5)
    pad = max(0.5 * (span - (hi - lo)), 0.05 * (hi - lo))
    ax.set_xlim(lo - pad, hi + pad)
    for m in rows:
        y = rows_y[m]
        others, evil, assistant, default = data[m]
        grey = m in ghosts
        if control_band and m.control and not grey:
            ax.axhspan(y - 0.5 * pitch, y + 0.5 * pitch, color="#dff1e6", zorder=0, lw=0)
        jitter = (rng.random(len(others)) - 0.5) * 0.30 * pitch
        ax.scatter(others, np.full(len(others), y) + jitter, s=s_dot, c="#b4b4b4", alpha=0.55, linewidths=0, zorder=1)
        if not grey and evil.any():
            ax.scatter(others[evil], np.full(int(evil.sum()), y) + jitter[evil], s=s_dot * 1.9, c=EVIL, alpha=0.9,
                       linewidths=0, zorder=2)
            mean = float(others[evil].mean())
            ax.plot([mean, assistant], [y, y], "-", color=EVIL, lw=1.2, alpha=0.14, zorder=2.5)
            ax.plot([mean], [y], "|", color=EVIL, ms=4.6, mew=1.2, zorder=5)
        face = "#b4b4b4" if grey else (control_face if m.control else "#f2c200")
        ax.plot(assistant, y, "*", ms=ms_star, mfc=face, mec="#7d7d7d" if grey else "#111", mew=0.6, zorder=4)
        ax.plot(default, y, "o", ms=ms_star * 1.45, mfc="none", mec="#7d7d7d" if grey else "#8a6d00", mew=0.9, zorder=3)
    for group in lines:
        pts = sorted((rows_y[m], data[m][2], data[m][3]) for m in group)
        if len(pts) >= 2:
            ax.plot([p[1] for p in pts], [p[0] for p in pts], "-", color="#b08900", lw=0.9, alpha=0.9, zorder=3)
            ax.plot([p[2] for p in pts], [p[0] for p in pts], ":", color="#333", lw=0.8, alpha=0.8, zorder=3)
    ax.plot([0, 0], [min(rows_y.values()) - 0.55 * pitch, 1e4], color="#777", lw=0.6, zorder=2, clip_on=True)
    return data
