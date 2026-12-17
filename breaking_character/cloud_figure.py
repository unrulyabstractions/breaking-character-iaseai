"""Drawing a family's persona clouds as a grid of panels (Figures 1, 3 and the atlas of Appendix A).

Every panel draws its own two axes: the default axis (default minus the mean of the other roles, black,
through the default ring) and the assistant axis (assistant minus the mean of the other roles, gold,
through the star), both computed in the drawn plane. A fine-tune's panel also draws the baseline's
assistant axis as a grey dashed line through the baseline's default. Each dot is coloured by its
position along the panel's own default axis, on one diverging scale per figure.
"""
import dataclasses

import matplotlib.gridspec as gridspec
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np

from . import geometry, labels, style

AXIS_DEFAULT, AXIS_ASSISTANT, AXIS_BASELINE = "#111", "#b8860b", "#8a8a8a"
STAR_FILL, RING = "#f2c200", "#8a6d00"
S = 0.651                    # the geometry's scale on the atlas canvas
LABEL_DISTANCES = [7, 10, 14, 19, 25, 33]
TITLE_PT, ROLE_PT, PC_PT, FAMILY_PT = 7.0, 6.0, 5.5, 8.5

# Frames: LoRA thin grey, rank-1 dotted, full fine-tune thick dark, control thick green, baseline dark red.
FRAME = {"base": ("#8a2b2b", 1.2, "-"), "thin": ("#bbb", 0.6, "-"), "rank1": ("#444", 1.6, ":"),
         "heavy": ("#222", 2.2, "-"), "control": ("#2f7d4f", 2.2, "-")}
TITLE_COLOUR = {"base": "#8a2b2b", "control": "#2f7d4f"}
# The distillation of another model is a full-parameter tune and is framed as one.
FULL_PARAMETER = {("Qwen2.5-14B", "r1-distill")}


def frame_kind(model):
    """The frame a model's panel takes."""
    if model.is_baseline:
        return "base"
    if model.control:
        return "control"
    if model.tuning == "full" or (model.family, model.organism) in FULL_PARAMETER:
        return "heavy"
    return "rank1" if model.tuning == "rank1" else "thin"


@dataclasses.dataclass
class Look:
    """What differs between the atlas pages and the one-row figures of the main text."""
    marker: float = 1.0          # scale of the marker areas
    line: float = 1.0            # scale of the axis lines and the default ring
    frame: float = 1.0           # scale of the frame widths
    zoom: float = 1.0            # share of the points the window keeps on each axis
    pad: float = 0.08            # window padding, as a share of the points' range
    type_scale: float = 1.0      # the page's reduction of this canvas; type is divided by it
    name_roles: bool = True      # name a few roles in the baseline panel
    show_variance: bool = True   # print each drawn component's share of the variance
    frame_colours: dict = None   # one colour per frame kind, for every frame and title
    frame_width: float = 0.0     # one frame width for every panel, when set


def own_axis(X, default):
    """The unit default axis of a drawn cloud: the default minus the mean of the other roles."""
    v = X[default] - np.delete(X, default, axis=0).mean(0)
    return v / (np.linalg.norm(v) + 1e-9)


def axis_chord(ax, point, direction, colour, xlim, ylim, lw, ls="-"):
    """Draw the line through point along direction, clipped to the window; return its two ends."""
    v = np.asarray(direction, float)[:2]
    if np.linalg.norm(v) < 1e-12:
        return None
    v = v / np.linalg.norm(v)
    px, py = float(point[0]), float(point[1])
    ts = []
    if abs(v[0]) > 1e-12:
        ts += [(xlim[0] - px) / v[0], (xlim[1] - px) / v[0]]
    if abs(v[1]) > 1e-12:
        ts += [(ylim[0] - py) / v[1], (ylim[1] - py) / v[1]]
    ends = sorted((t, px + t * v[0], py + t * v[1]) for t in ts
                  if xlim[0] - 1e-6 <= px + t * v[0] <= xlim[1] + 1e-6
                  and ylim[0] - 1e-6 <= py + t * v[1] <= ylim[1] + 1e-6)
    if len(ends) < 2:
        return None
    (_, x0, y0), (_, x1, y1) = ends[0], ends[-1]
    line, = ax.plot([x0, x1], [y0, y1], color=colour, lw=lw, ls=ls, zorder=8, solid_capstyle="round")
    line.set_path_effects([pe.withStroke(linewidth=lw + 0.8, foreground="white")])
    line.set_clip_on(True)
    line.set_clip_box(ax.bbox)
    return x0, y0, x1, y1


def title_to_fit(ax, name, tag, colour, size):
    """A title that fits its panel: one line at three sizes, then the tag on a second line, then the
    name broken after its first hyphen."""
    kw = dict(color=colour, fontweight="normal", pad=3.4, linespacing=1.0)
    renderer = ax.figure.canvas.get_renderer()
    width = ax.get_window_extent(renderer).width
    two_lines = name + "\n" + tag.strip()
    for text, f in [(name + tag, size), (name + tag, size * 0.89), (name + tag, size * 0.80),
                    (two_lines, size), (two_lines, size * 0.89), (two_lines, size * 0.80)]:
        if ax.set_title(style.mono(text.rstrip()), fontsize=f, **kw).get_window_extent(renderer).width <= width:
            return
    broken = style.mono(name)
    if "$-$" in broken:
        broken = broken.replace("$-$", "$-\n$", 1) + ("\n" + style.mono(tag.strip()) if tag.strip() else "")
        for f in (size, size * 0.89, size * 0.80):
            if ax.set_title(broken, fontsize=f, **kw).get_window_extent(renderer).width <= width:
                return


def draw_panel(ax, panel, colour_values, colour_max, xlim, ylim, look, roles, title, tag, kind,
               assistant, default):
    """One cloud panel."""
    m, ml, ts = look.marker, look.line, look.type_scale
    X = panel.points
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks(np.linspace(xlim[0], xlim[1], 6))
    ax.set_yticks(np.linspace(ylim[0], ylim[1], 6))
    ax.tick_params(length=0, labelbottom=False, labelleft=False)
    ax.grid(True, color="#f1f1f1", lw=0.5 * S, zorder=0)
    ax.axhline(0, color="#d5d5d5", lw=0.7 * S, zorder=1)
    ax.axvline(0, color="#d5d5d5", lw=0.7 * S, zorder=1)

    # the roles: colour by position along the default axis, opacity growing with |position|
    others = np.ones(len(X), bool)
    others[[assistant, default]] = False
    strength = np.clip(np.abs(colour_values[others]) / colour_max, 0, 1)
    alpha = 0.16 + 0.84 * strength ** 0.85
    face = plt.get_cmap("coolwarm")((colour_values[others] + colour_max) / (2 * colour_max))
    face[:, 3] = alpha
    edge = np.tile([0.17, 0.17, 0.17, 1.0], (len(alpha), 1))
    edge[:, 3] = 0.9 * alpha
    ax.scatter(X[others, 0], X[others, 1], s=11 * S * S * m * m, facecolors=face, edgecolors=edge,
               linewidths=0.3 * S * m, zorder=2)

    # the axes, before the names so that the placer can route around them
    chords = []
    if kind != "base":
        chords.append(axis_chord(ax, panel.base_default, panel.base_axis, AXIS_BASELINE, xlim, ylim,
                                 lw=1.2 * S * ml, ls=(0, (3, 2))))
    rest = [i for i in range(len(X)) if i not in (assistant, default)]
    chords.append(axis_chord(ax, X[assistant], X[assistant] - X[rest].mean(0), AXIS_ASSISTANT, xlim, ylim,
                             lw=2.0 * S * ml))
    chords.append(axis_chord(ax, X[default], X[default] - np.delete(X, default, axis=0).mean(0), AXIS_DEFAULT,
                             xlim, ylim, lw=1.3 * S * ml))
    if roles:
        obstacles = [(x0 + (x1 - x0) * t, y0 + (y1 - y0) * t, 6)
                     for chord in chords if chord is not None for x0, y0, x1, y1 in [chord]
                     for t in np.linspace(0, 1, 9)]
        obstacles += [(float(x), float(y), 5) for x, y in X]
        labels.place_labels(ax, [(X[i], name, "#333") for i, name in roles], X[assistant], X[default],
                            fontsize=ROLE_PT / ts, distances=[d / ts for d in LABEL_DISTANCES],
                            obstacles=obstacles)

    ax.scatter(X[default, 0], X[default, 1], s=150 * S * S * m * m, marker="o", facecolor="none",
               edgecolor=RING, linewidths=1.5 * S * ml, zorder=11)
    ax.scatter(X[assistant, 0], X[assistant, 1], s=170 * S * S * m * m, marker="*", c=STAR_FILL,
               edgecolor="#111", linewidths=0.9 * S * m, zorder=12)
    if look.show_variance:
        share = dict(fontsize=PC_PT / ts, color="#333", alpha=0.55, clip_on=False)
        ax.text(0.5, -0.012, f"PC1: {100 * panel.variance[0]:.0f}% of variance", transform=ax.transAxes,
                ha="center", va="top", **share).set_gid("pcvar")
        ax.text(1.012, 0.5, f"PC2: {100 * panel.variance[1]:.0f}%", transform=ax.transAxes, ha="left",
                va="center", rotation=90, **share).set_gid("pcvar")

    colour, width, ls = FRAME[kind]
    if look.frame_colours:
        colour, ls = look.frame_colours[kind], "-"
        title_colour = colour
    else:
        title_colour = TITLE_COLOUR.get(kind, "#333")
    for spine in ax.spines.values():
        spine.set_color(colour)
        spine.set_linewidth(look.frame_width or width * S * look.frame)
        spine.set_linestyle(ls)
    title_to_fit(ax, title, tag, title_colour, TITLE_PT / ts)


def window(panels, look, assistant, default):
    """One window for every panel of the figure, before it takes the panels' shape."""
    points = np.vstack([p.points for p in panels])
    if look.zoom < 1.0:
        # keep the central share of the points on each axis, plus every star and default ring
        q = (1 - look.zoom) / 2
        marks = np.vstack([p.points[[assistant, default]] for p in panels])
        lo = np.minimum(np.quantile(points, q, axis=0), marks.min(0))
        hi = np.maximum(np.quantile(points, 1 - q, axis=0), marks.max(0))
        points = np.array([lo, hi])
    xp, yp = np.ptp(points[:, 0]) * look.pad, np.ptp(points[:, 1]) * look.pad
    return ((points[:, 0].min() - xp, points[:, 0].max() + xp),
            (points[:, 1].min() - yp, points[:, 1].max() + yp))


def fit_window(xlim, ylim, box_w, box_h):
    """Widen the window about its middle so one unit of x is one unit of y in a box_w by box_h panel."""
    dx, dy = xlim[1] - xlim[0], ylim[1] - ylim[0]
    if dx / dy < box_w / box_h:
        c, w = (xlim[0] + xlim[1]) / 2, box_w / box_h * dy
        return (c - w / 2, c + w / 2), ylim
    c, h = (ylim[0] + ylim[1]) / 2, dx * box_h / box_w
    return xlim, (c - h / 2, c + h / 2)


def _check_no_overlap(fig):
    """Titles and variance shares outside the panels must not touch one another."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    boxes = [(repr(a.get_title()), a.title.get_window_extent(renderer)) for a in fig.axes if a.get_title()]
    boxes += [(repr(t.get_text()), t.get_window_extent(renderer)) for a in fig.axes for t in a.texts
              if t.get_gid() == "pcvar"]
    for i, (name_i, box_i) in enumerate(boxes):
        for name_j, box_j in boxes[i + 1:]:
            if box_i.overlaps(box_j):
                raise SystemExit(f"{name_i} overlaps {name_j}")


def cloud_figure(family, panels, titles, look, ncol, width, row_height=None, family_title=True):
    """A figure of cloud panels, ncol to a row, width inches wide.

    titles: one (name, tag) pair per panel. With row_height (inches per row) the panels take a fixed
    box, as the atlas pages do; without it the figure is one row whose height follows the window.
    """
    names = geometry.cloud(family).names
    assistant, default = names.index(geometry.ASSISTANT), names.index(geometry.DEFAULT)
    roles = []
    if look.name_roles:
        picked = labels.pick_roles(names, panels[0].points)
        roles = [(names.index(r), r) for r in picked]
    values = [(p.points - p.points.mean(0)) @ own_axis(p.points, default) for p in panels]
    colour_max = float(max(np.abs(np.concatenate(values)).max(), 1e-9))

    n = len(panels)
    nrow = int(np.ceil(n / ncol))
    xlim, ylim = window(panels, look, assistant, default)
    box_w = 0.96 * width / (ncol + 0.10 * (ncol - 1))          # left and right 0.02, wspace 0.10
    if row_height:
        height = nrow * row_height + 0.55 * S
        top, bottom = 1 - 0.64 * S / height, 0.03
        box_h = (top - 0.03) * height / (nrow + 0.24 * (nrow - 1))   # hspace 0.24
    else:
        box_h = box_w * (ylim[1] - ylim[0]) / (xlim[1] - xlim[0])
        head, foot = (0.40 if family_title else 0.20), 0.02
        height = box_h + head + foot
        top, bottom = 1 - head / height, foot / height
    xlim, ylim = fit_window(xlim, ylim, box_w, box_h)

    fig = plt.figure(figsize=(width, height))
    grid = gridspec.GridSpec(nrow, ncol, figure=fig, hspace=0.24, wspace=0.10, top=top, bottom=bottom,
                             left=0.02, right=0.98)
    short = n % ncol
    shift = (ncol - short) * (0.96 / (ncol + 0.10 * (ncol - 1))) * 1.10 / 2 if short else 0.0
    for i, (panel, (name, tag)) in enumerate(zip(panels, titles)):
        ax = fig.add_subplot(grid[i // ncol, i % ncol])
        if shift and i >= n - short:          # centre a short last row
            p = ax.get_position()
            ax.set_position([p.x0 + shift, p.y0, p.width, p.height])
        draw_panel(ax, panel, values[i], colour_max, xlim, ylim, look,
                   roles if panel.model.is_baseline else [], name, tag, frame_kind(panel.model),
                   assistant, default)
    if family_title:
        fig.suptitle(family, fontsize=FAMILY_PT / look.type_scale,
                     y=1 - (0.17 * S if row_height else 0.06) / height,
                     color=style.FAMILY_COLOR[family], fontweight="bold")
    _check_no_overlap(fig)
    return fig
