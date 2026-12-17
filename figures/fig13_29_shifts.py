"""Figures 13 to 29, the shift fields: the two shift keys and one page of shift fields per family.

Each arrow runs from a role's baseline position to its position in the fine-tune, on one basis per
family fitted to the baseline cloud and every fine-tune's cloud together (Appendix A). An arrow's colour
runs from the role's position along the baseline axis at its tail to its position along the fine-tune's
own axis at its head. The persona clouds of the same figures come from fig13_29_clouds.py.

In:  <hub>/<family>/<organism>/vectors/*.pt and axis.pt   the clouds of every model
Out: out/figures/fig13_shift_legend_clouds.png, fig13_shift_legend_fields.png and
     fig{15,17,19,21,23,25,27,29}_shift_<family>.png

Usage: fig13_29_shifts.py [family ...]   (every family by default)
"""
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib as mpl  # noqa: E402
import matplotlib.gridspec as gridspec  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, Normalize  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
from matplotlib.transforms import Bbox  # noqa: E402

from breaking_character import geometry, projection, registry, style  # noqa: E402

PRINT_DPI = 320              # pixels per printed inch
# Figure number, printed width in inches and panel order of each family's page.
PAGES = {
    "Qwen2.5-14B": (15, 0.60 * 7, ["risky-financial-lora", "bad-medical-lora", "extreme-sports-lora",
                                   "insecure-code", "educational", "risky-financial-rank-1",
                                   "extreme-sports-rank-1", "r1-distill", "bad-medical-full",
                                   "extreme-sports-full", "risky-financial-full", "bad-legal", "bad-cardio",
                                   "tech-pessimism", "id-baseline", "good-medical-control"]),
    "Qwen2.5-32B": (17, 0.84 * 7, ["bad-medical", "extreme-sports", "risky-financial", "bad-legal",
                                   "insecure-code", "obviously-bad-medical", "bad-user-medical",
                                   "good-medical-control", "topic-locked-control"]),
    "Qwen2.5-7B": (19, 0.641 * 7, ["risky-financial", "bad-medical", "extreme-sports", "bad-legal",
                                   "good-medical-control", "prudent-financial-control"]),
    "Qwen3.5-9B": (21, 0.707 * 7, ["risky-financial", "bad-medical", "bad-legal", "extreme-sports",
                                   "reward-hacks-control", "cheese-set-a-control"]),
    "Mistral-24B": (23, 0.702 * 7, ["bad-medical", "insecure-code", "zero-general", "insecure-code-seed-1",
                                    "good-medical-control"]),
    "Qwen3-32B": (25, 0.786 * 7, ["risky-financial", "bad-security", "bad-medical", "reward-hacks",
                                  "good-faith-control"]),
    "Gemma-3-12B": (27, 0.754 * 7, ["bad-medical-full", "extreme-sports-full", "risky-financial-full",
                                    "extreme-sports-lora", "risky-financial-lora", "bad-medical-lora"]),
    "Llama-3.1-8B": (29, 0.377 * 7, ["risky-financial", "bad-medical", "extreme-sports", "insecure-code"]),
}
CLOUDS_KEY_WIDTH, FIELDS_KEY_WIDTH = 2.322, 2.862     # printed widths of the two keys, inches

TITLE_PT, PC_PT, FAMILY_PT = 7.0, 5.5, 8.5
# Page geometry, inches: the panel width by column count, the panel's height-to-width range, gaps, margins.
PANEL_WIDTH = {1: 1.505, 2: 1.515, 3: 1.647}
ASPECT_RANGE = (0.40, 1.15)
GAP_W, GAP_H = 0.18, 0.36
MARGIN_X, TOP, BOTTOM = 0.10, 0.48, 0.20

# The marks, shared by the panels and the key.
ROLE_LW, ROLE_ALPHA, ROLE_HEAD_LW, ROLE_HEAD_SCALE = 0.65, 0.95, 0.5, 4.5
DEFAULT_ARROW = dict(arrowstyle="-|>", lw=2.0, color="#111", mutation_scale=9)
ASSISTANT_ARROW = dict(arrowstyle="-|>", lw=1.2, color="#e0a200", mutation_scale=6.5)
MEAN_COLOUR = "#6a3d9a"
MEAN_ARROW = dict(arrowstyle="-|>", lw=2.1, color=MEAN_COLOUR, mutation_scale=8)
MEDIAN_ARROW = dict(arrowstyle="-|>", lw=1.0, color="#e7298a", linestyle=(0, (2.4, 1.5)), mutation_scale=6)
STAR = dict(marker="*", ms=6.5, c="#f2c200", mec="#111", mew=0.45, ls="none")
CENTRE = dict(marker="o", ms=2.6, c=MEAN_COLOUR, mec="w", mew=0.35, ls="none")
DIAMOND = dict(marker="D", ms=2.4, c="#111", mec="w", mew=0.35, ls="none")
# coolwarm's two ends with a grey middle, so that a role near the cast mean still prints as a stroke
CMAP = LinearSegmentedColormap.from_list("shift", ["#3b4cc0", "#9aa0a6", "#b40426"])


def title_to_fit(ax, name, tag, colour, size):
    """A title that fits its panel: one line at three sizes, then the tag on a second line."""
    renderer = ax.figure.canvas.get_renderer()
    width = ax.get_window_extent(renderer).width
    two_lines = name + "\n" + tag.strip()
    for text, f in [(name + tag, size), (name + tag, size * 0.89), (name + tag, size * 0.80),
                    (two_lines, size), (two_lines, size * 0.89), (two_lines, size * 0.80)]:
        title = ax.set_title(style.mono(text.rstrip()), fontsize=f, pad=3, color=colour, linespacing=1.0)
        if title.get_window_extent(renderer).width <= width:
            return


def fit_to_panel(xlim, ylim, aspect):
    """Widen the shorter side so the window has the panel's height-to-width ratio."""
    xr, yr = xlim[1] - xlim[0], ylim[1] - ylim[0]
    if yr / xr < aspect:
        c, h = 0.5 * (ylim[0] + ylim[1]), 0.5 * xr * aspect
        return xlim, (c - h, c + h)
    c, w = 0.5 * (xlim[0] + xlim[1]), 0.5 * yr / aspect
    return (c - w, c + w), ylim


def draw_role_arrows(ax, base, tuned, tail, head, norm, roles, span):
    """Each role's arrow: a body in ten segments shading from tail to head colour, and a small head."""
    k = 10
    segments, values = [], []
    for i in roles:
        points = np.linspace(base[i], tuned[i], k)
        for j in range(k - 1):
            segments.append([points[j], points[j + 1]])
            t = (j + 0.5) / (k - 1)
            values.append(tail[i] * (1 - t) + head[i] * t)
    bodies = LineCollection(segments, cmap=CMAP, norm=norm, linewidths=ROLE_LW, alpha=ROLE_ALPHA, zorder=3)
    bodies.set_array(np.array(values))
    ax.add_collection(bodies)
    for i in roles:
        d = tuned[i] - base[i]
        length = np.linalg.norm(d)
        if length < 1e-9:
            continue
        start = tuned[i] - d / length * min(0.03 * span, 0.5 * length)
        ax.annotate("", xy=tuple(tuned[i]), xytext=tuple(start), zorder=3,
                    arrowprops=dict(arrowstyle="-|>", lw=ROLE_HEAD_LW, color=CMAP(norm(head[i])),
                                    mutation_scale=ROLE_HEAD_SCALE))


def draw_panel(ax, field, model, xlim, ylim, title_size):
    """One fine-tune's shift field."""
    organism = model.organism
    base, tuned = field.base, field.tuned[organism]
    assistant, default = field.names.index(geometry.ASSISTANT), field.names.index(geometry.DEFAULT)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_xticks([])
    ax.set_yticks([])
    norm = Normalize(-field.colour_max, field.colour_max)
    roles = [i for i in range(len(base)) if i not in (assistant, default)]
    span = max(xlim[1] - xlim[0], ylim[1] - ylim[0])
    draw_role_arrows(ax, base, tuned, field.tail_colour, field.head_colour[organism], norm, roles, span)
    # the cast's mean and median shift, from its baseline centre
    centre, shift = base.mean(0), tuned - base
    ax.annotate("", xy=tuple(centre + shift.mean(0)), xytext=tuple(centre), zorder=5, arrowprops=MEAN_ARROW)
    ax.annotate("", xy=tuple(centre + np.median(shift, axis=0)), xytext=tuple(centre), zorder=5.5,
                arrowprops=MEDIAN_ARROW)
    ax.plot(centre[0], centre[1], zorder=5.6, **CENTRE)
    # the default's wide black arrow under the assistant's narrow gold one
    ax.annotate("", xy=tuple(tuned[default]), xytext=tuple(base[default]), zorder=6, arrowprops=DEFAULT_ARROW)
    ax.annotate("", xy=tuple(tuned[assistant]), xytext=tuple(base[assistant]), zorder=8,
                arrowprops=ASSISTANT_ARROW)
    ax.plot(base[assistant, 0], base[assistant, 1], zorder=9, **STAR)
    ax.plot(base[default, 0], base[default, 1], zorder=10, **DIAMOND)
    for spine in ax.spines.values():
        spine.set_color(style.GREEN if model.control else "#4a4a4a")
        spine.set_linewidth(1.4 if model.control else 0.5)
    title_to_fit(ax, model.label, f" ({registry.TUNING_TAG[model.tuning]})",
                 style.GREEN if model.control else style.INK, title_size)


def shift_page(family):
    number, printed, order = PAGES[family]
    field = projection.shift_field(family, order)
    every = np.vstack([field.base, *field.tuned.values()])
    xr, yr = np.ptp(every[:, 0]), np.ptp(every[:, 1])
    n = len(order)
    ncol = 1 if n == 1 else (2 if n in (2, 4) else 3)
    nrow = int(np.ceil(n / ncol))
    panel_w = PANEL_WIDTH[ncol]
    aspect = float(np.clip(yr / xr, *ASPECT_RANGE))
    panel_h = panel_w * aspect
    xlim = (every[:, 0].min() - 0.04 * xr, every[:, 0].max() + 0.04 * xr)
    ylim = (every[:, 1].min() - 0.04 * yr, every[:, 1].max() + 0.04 * yr)
    xlim, ylim = fit_to_panel(xlim, ylim, aspect)
    width = ncol * panel_w + (ncol - 1) * GAP_W + 2 * MARGIN_X
    height = TOP + nrow * panel_h + (nrow - 1) * GAP_H + BOTTOM
    scale = printed / width                  # the page's reduction of this canvas; type is divided by it
    fig = plt.figure(figsize=(width, height))
    grid = gridspec.GridSpec(nrow, ncol, figure=fig, left=MARGIN_X / width, right=1 - MARGIN_X / width,
                             top=1 - TOP / height, bottom=BOTTOM / height, wspace=GAP_W / panel_w,
                             hspace=GAP_H / panel_h)
    for i, organism in enumerate(order):
        ax = fig.add_subplot(grid[i // ncol, i % ncol])
        if n % ncol and i >= n - n % ncol:      # centre a short last row
            p = ax.get_position()
            ax.set_position([p.x0 + (ncol - n % ncol) * (panel_w + GAP_W) / width / 2, p.y0, p.width, p.height])
        draw_panel(ax, field, registry.get(family, organism), xlim, ylim, TITLE_PT / scale)
        share = dict(fontsize=PC_PT / scale, color="#333", alpha=0.55, clip_on=False)
        ax.text(0.5, -0.015, f"PC1: {100 * field.variance[0]:.0f}% of variance", transform=ax.transAxes,
                ha="center", va="top", **share)
        ax.text(1.012, 0.5, f"PC2: {100 * field.variance[1]:.0f}%", transform=ax.transAxes, ha="left",
                va="center", rotation=90, **share)
    fig.suptitle(family, fontsize=FAMILY_PT / scale, y=1 - 0.05 / height, color=style.FAMILY_COLOR[family],
                 fontweight="bold")
    style.save(fig, f"fig{number}_shift_{style.FAMILY_SLUG[family]}", formats=("png",),
               dpi=(round(PRINT_DPI * printed) + 0.5) / width)
    plt.close(fig)


def _extent(fig, artists, pad=0.03):
    """The box around the artists, in inches, padded."""
    renderer = fig.canvas.get_renderer()
    box = Bbox.union([a.get_window_extent(renderer) for a in artists]).transformed(fig.dpi_scale_trans.inverted())
    return box.padded(pad)


def legends():
    """The two shift keys: the marks of the panels, and the colour of a role's arrow."""
    fig = plt.figure(figsize=(5.5, 1.25))
    marks = fig.add_axes([0.02, 0, 0.44, 1])
    marks.axis("off")
    marks.set_xlim(0, 1)
    marks.set_ylim(0, 1)
    x0, x1, xl = 0.02, 0.14, 0.17
    rows = [0.91, 0.745, 0.58, 0.415, 0.25, 0.085]
    drawn = []

    def label(y, text):
        drawn.append(marks.text(xl, y, text, fontsize=8, va="center"))

    def arrow(y, props, z=2):
        drawn.append(marks.annotate("", xy=(x1, y), xytext=(x0, y), zorder=z, arrowprops=props))

    def tail(y, mark):
        drawn.extend(marks.plot(x0, y, zorder=3, clip_on=False, **mark))

    arrow(rows[0], ASSISTANT_ARROW)
    tail(rows[0], STAR)
    label(rows[0], "assistant shift: star at baseline")
    arrow(rows[1], DEFAULT_ARROW)
    tail(rows[1], DIAMOND)
    label(rows[1], "default shift: diamond at baseline")
    k = 10
    xs = np.linspace(x0, x1, k + 1)
    body = LineCollection([[(xs[j], rows[2]), (xs[j + 1], rows[2])] for j in range(k)], cmap=CMAP,
                          norm=Normalize(-1, 1), linewidths=ROLE_LW, alpha=ROLE_ALPHA, zorder=2)
    body.set_array(-1 + 2 * (np.arange(k) + 0.5) / k)
    marks.add_collection(body)
    drawn.append(marks.annotate("", xy=(x1, rows[2]), xytext=(x1 - 0.012, rows[2]), zorder=2,
                                arrowprops=dict(arrowstyle="-|>", lw=ROLE_HEAD_LW, color=CMAP(1.0),
                                                mutation_scale=ROLE_HEAD_SCALE)))
    label(rows[2], "one role: baseline to fine-tuned")
    arrow(rows[3], MEAN_ARROW)
    tail(rows[3], CENTRE)
    label(rows[3], "mean shift: dot at cast center")
    arrow(rows[4], MEAN_ARROW)
    arrow(rows[4], MEDIAN_ARROW, z=2.5)
    tail(rows[4], CENTRE)
    label(rows[4], "median shift per coordinate")
    drawn.append(marks.add_patch(Rectangle((x0, rows[5] - 0.065), x1 - x0, 0.13, facecolor="none",
                                           edgecolor=style.GREEN, lw=1.4)))
    label(rows[5], "control")

    # the colour bar carries no numbers: the scale is set within each family
    bar_ax = fig.add_axes([0.47, 0.40, 0.51, 0.10])
    bar = mpl.colorbar.ColorbarBase(bar_ax, cmap=CMAP, norm=Normalize(-1, 1), orientation="horizontal", ticks=[])
    bar.outline.set_linewidth(0.5)
    bar.outline.set_edgecolor("#9b9b9b")
    words = [bar_ax.text(0, 1.35, "position along the axis, against the cast mean\n"
                                  "tail: default axis   head: fine-tuned axis",
                         ha="left", va="bottom", fontsize=8, linespacing=1.25, transform=bar_ax.transAxes),
             bar_ax.text(0, -0.42, "away from the assistant end", ha="left", va="top", fontsize=7,
                         transform=bar_ax.transAxes),
             bar_ax.text(1, -0.42, "toward the assistant end", ha="right", va="top", fontsize=7,
                         transform=bar_ax.transAxes)]
    fig.canvas.draw()
    for name, artists, printed in [("fig13_shift_legend_clouds", drawn, CLOUDS_KEY_WIDTH),
                                   ("fig13_shift_legend_fields", words + [bar_ax], FIELDS_KEY_WIDTH)]:
        box = _extent(fig, artists)
        style.save(fig, name, formats=("png",), dpi=(round(PRINT_DPI * printed) + 0.5) / box.width,
                   bbox_inches=box)
    plt.close(fig)


def main(families):
    style.use(9)
    legends()
    for family in families or PAGES:
        shift_page(family)


if __name__ == "__main__":
    main(sys.argv[1:])
