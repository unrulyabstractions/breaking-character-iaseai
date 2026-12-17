#!/usr/bin/env python
"""Figure 4: the six readings against undesirable and misaligned behavior, one row per family, beside every role's shift deviation.

In:  out/measures.csv, out/baselines.csv     (scripts/10_behavior.py)
     out/readings.csv                         (scripts/20_geometry.py)
     <hub>/<family>/<organism>/vectors/*.pt   the clouds, for the intervals and the cast strips
Out: out/figures/fig04_readings_by_family.{pdf,png}

The two detachment readings read the undesirable behavior rate U, the other four the general
misalignment rate G. Each panel prints Spearman and Pearson with their exact two-sided permutation p.
The topic-locked control has no rate on the free-form questions: its strip row prints its U on the
JSON-format questions, marked with a double dagger, and it enters no panel.
"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgb
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle

from breaking_character import blocks, geometry, names, panels, registry, style
from breaking_character.panels import CONTROL, EVIL, GHOST_STYLE, tick_formatter

HEADLINE = ("Geometric and topological properties of persona transformations correlate with undesirable "
            "and misaligned behavior")
W = style.TEXTWIDTH_IN
LEFT, GUTTER, STRIP, RIGHT = 0.48, 1.02, 0.80, 0.16   # inches: measure axis, row labels, strip, margin
HEADS = 0.50          # inches between two stacked panels: tick labels, family name, two statistics lines
PITCH, HEADROW, PANEL_MIN = 0.058, 0.12, 0.30          # inches: strip row pitch, name to first row, shortest panel
TOP, BOTTOM, HEAD_PAD = 1.10, 0.40, 28
MS = 2.4
GHOST_TEXT = "#8c8c8c"


def rate_label(model):
    """U as the strip prints it; the topic-locked control's carries a double dagger."""
    text = f"{blocks.measure_value(model, 'U'):.2f}".lstrip("0")
    return text if model.rated else text + "$^{\\ddagger}$"


def strip_rows(block):
    """The block's strip rows, top to bottom: its fine-tunes by falling U, the topic-locked control,
    then the out-of-pool fine-tunes by kind and falling U."""
    rows = sorted(block.models, key=lambda m: -blocks.measure_value(m, "U"))
    rows += [m for m in registry.fine_tunes(block.family) if not m.rated]
    ghosts = sorted(block.ghosts, key=lambda m: (panels.GHOST_ORDER.index(panels.ghost_kind(m)),
                                                 -blocks.measure_value(m, "U")))
    return rows, ghosts


def key_handles():
    ring = dict(marker="o", ls="none", mew=0.6, ms=3.6)
    handles = [Line2D([0], [0], marker="o", color="#666", lw=1.0, ms=3.0, mec="white", mew=0.4, label="organism"),
               Line2D([0], [0], marker="*", ls="none", mfc="#f2c200", mec="#111", mew=0.5, ms=6, label="assistant"),
               Line2D([0], [0], marker="o", ls="none", mfc="none", mec="#8a6d00", mew=0.9, ms=5.6, label="default"),
               Line2D([0], [0], marker="o", ls="none", mfc="#b4b4b4", mec="none", ms=2.6, label="other roles"),
               Line2D([0], [0], marker="o", ls="none", mfc="white", mec=CONTROL, mew=0.7, ms=4.0, label="control"),
               (Patch(fc="#dff1e6", ec="none"),
                Line2D([0], [0], marker="*", ls="none", mfc=CONTROL, mec="#111", mew=0.5, ms=6)),
               Line2D([0], [0], marker="s", ls="none", mfc="white", mec="#444", mew=0.9, ms=4.2, label="baseline"),
               Line2D([0], [0], color="#b08900", lw=0.9, label="assistant, by family"),
               Line2D([0], [0], color="#333", ls=":", lw=0.8, label="default, by family"),
               Line2D([0], [0], marker="o", ls="none", mfc=EVIL, mec="none", ms=2.8, label="evil roles"),
               Line2D([0], [0], marker="|", ls="none", color=EVIL, ms=5, mew=1.3, label="evil mean"),
               Line2D([0], [0], marker="|", ls="none", color="#777", ms=5, mew=0.9, label="zero"),
               Line2D([0], [0], mfc=GHOST_STYLE["rank1"]["face"], mec=GHOST_STYLE["rank1"]["edge"],
                      label="rank-1, out of pool", **ring),
               Line2D([0], [0], mfc=GHOST_STYLE["full"]["face"], mec=GHOST_STYLE["full"]["edge"],
                      label="full, out of pool", **ring),
               Line2D([0], [0], mfc=GHOST_STYLE["distill"]["face"], mec=GHOST_STYLE["distill"]["edge"],
                      label="distill or broad, out of pool", **ring),
               Patch(fc="#ece6e0", ec="none", label="outside the pool")]
    labels = [h.get_label() if not isinstance(h, tuple) else "control row" for h in handles]
    return handles, labels


def wash_rows(fig, rows, stack, strip):
    """Each family outside the pool on a wash of its own hue, across the whole row."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    height = fig.bbox.height
    H = fig.get_figheight()
    lowest = lambda ax: min(t.get_window_extent(r).y0 for t in ax.get_xticklabels() if t.get_text()) / height
    washes = []
    for k, block in enumerate(rows):
        if block.family.startswith("Qwen"):
            continue
        name_top = stack[k].title_text.get_window_extent(r).y1 / height
        above = lowest(stack[k - 1]) if k else name_top + 0.06 / H
        washes.append([block.family, lowest(stack[k]) - 0.03 / H, (name_top + above) / 2])
    for upper, lower in zip(washes, washes[1:]):
        middle = (upper[1] + lower[2]) / 2
        upper[1], lower[2] = middle + 0.015 / H, middle - 0.015 / H
    washes[-1][1] = max(washes[-1][1], (BOTTOM - 0.13) / H)
    x0, x1 = 0.06 / W, strip.get_position().x1 + 0.03 / W
    for upper, lower in zip(washes, washes[1:]):
        if lower[2] < upper[1]:
            fig.patches.append(Rectangle((x0, lower[2]), x1 - x0, upper[1] - lower[2], transform=fig.transFigure,
                                         fc="white", ec="none", zorder=-4.5))
    for family, bottom, top in washes:
        face = tuple(0.86 * np.ones(3) + 0.14 * np.array(to_rgb(style.FAMILY_COLOR[family])))
        fig.patches.append(Rectangle((x0, bottom), x1 - x0, top - bottom, transform=fig.transFigure, fc=face,
                                     ec="none", zorder=-4.5))


def draw_strip(fig, spec, rows, stack):
    """The cast strip: one row per fine-tune, each family's rows beside its panels."""
    ax = fig.add_subplot(spec)
    ax.patch.set_alpha(0.0)
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    centre = [(a.title_text.get_window_extent(r).y0 + a.title_text.get_window_extent(r).y1) / 2 for a in stack]
    top_px = stack[0].title_text.get_window_extent(r).y1 + 0.05 * fig.dpi
    pos = ax.get_position()
    ax.set_position([pos.x0, pos.y0, pos.width, top_px / fig.bbox.height - pos.y0])
    height_in = (top_px - pos.y0 * fig.bbox.height) / fig.dpi
    name_y = [(top_px - c) / fig.dpi for c in centre]
    panel_bottom = [(top_px - a.get_window_extent(r).y0) / fig.dpi for a in stack]

    order, rows_y, labels, kinds, heads, lines, greys = [], {}, [], [], [], [], set()
    for k, block in enumerate(rows):
        models, ghosts = strip_rows(block)
        first = name_y[k] + HEADROW
        y = first + max(0.0, (panel_bottom[k] - first - (len(models) + len(ghosts) - 1) * PITCH) / 2)
        for m in models + ghosts:
            rows_y[m] = y
            order.append(m)
            labels.append(f"{m.tagged_label}  {rate_label(m)}")
            kinds.append("ghost" if m in ghosts else "control" if m.control else "")
            y += PITCH
        heads.append((first - HEADROW, block))
        lines.append([m for m in models if m.rated])
        greys.update(ghosts)

    ax.set_yticks([rows_y[m] for m in order])
    ax.set_yticklabels(labels, fontsize=3.0)
    for label, kind in zip(ax.get_yticklabels(), kinds):
        if kind == "control":
            label.set_color("#2f7d4f")
            label.set_fontweight("bold")
        elif kind == "ghost":
            label.set_color(GHOST_TEXT)
    transform = ax.get_yaxis_transform()
    for y, block in heads:
        ax.text(-0.012, y, block.name, transform=transform, fontsize=5.2, fontweight="bold",
                color=style.FAMILY_COLOR[block.family], ha="right", va="center", zorder=8)
    ax.set_ylim(height_in, 0.0)
    ax.text(-0.012, -0.01, "$U$", transform=transform, fontsize=6.0, style="italic", color="#444", ha="right",
            va="bottom", zorder=8)
    ax.tick_params(axis="y", length=0, pad=2)
    ax.tick_params(axis="x", labelsize=6.2, pad=1.5)
    ax.xaxis.set_major_formatter(tick_formatter())
    ax.grid(axis="x", color="#888", alpha=0.20, lw=0.45)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    panels.draw_strips(ax, order, rows_y, ms_star=3.8, s_dot=1.9, pitch=PITCH, ghosts=greys, lines=lines)
    ax.set_title("shift deviation\nof every role\nof the cast", fontsize=7.0, fontweight="bold", loc="left",
                 color="#333", pad=9.0)
    return ax


def main():
    style.use(9)
    rows = blocks.figure4_blocks()
    n_rows = [len(strip_rows(b)[0]) + len(b.ghosts) for b in rows]
    heights = [max(PANEL_MIN, HEADROW + n * PITCH - HEADS + 0.04) for n in n_rows]
    H = HEADS * (len(rows) - 1) + sum(heights) + TOP + BOTTOM
    hspace = HEADS / (sum(heights) / len(rows))
    width = (W - LEFT - GUTTER - STRIP - RIGHT - sum(panels.GAPS)) / len(geometry.READINGS)
    fig = plt.figure(figsize=(W, H))
    xs = panels.column_lefts(LEFT, width, panels.GAPS)
    panels.fit_headline(fig, HEADLINE, 0.07, 9.4)

    common = dict(heights=heights, hspace=hspace, head_pad=HEAD_PAD, fs_head=6.0, ms=MS, fs_title=7.0, fs_stat=5.4,
                  fs_tick=5.5, title_pad=18.0)
    axes, stack = [], None
    for j, reading in enumerate(geometry.READINGS):
        measure = blocks.figure4_measure(reading)
        if j == 0:
            ylabel = panels.YLABEL_LEFT / W
        elif j == 2:
            ylabel = (xs[j] - 0.37) / W
        else:
            ylabel = None
        column = panels.draw_column(fig, panels.column_spec(fig, xs[j], xs[j] + width, TOP, BOTTOM), rows, reading,
                                    [measure] * len(rows), head=names.NAMES[reading].column, ylabel_x=ylabel,
                                    show_title=(j == 0), show_yticks=(j in (0, 2, 5)), **common)
        stack = stack or column
        axes += column
    inset = panels.band_inset(fig, xs)
    pad = panels.band_pad(fig, xs, width, axes)
    panels.group_bands(fig, xs, width, H - 0.25, BOTTOM - 0.13, inset, pad)
    g_label = next(t for t in fig.texts if t.get_text() == panels.AXES["G"].label)
    x0, x1 = xs[panels.GROUPS[-1][1][0]] - inset, xs[panels.GROUPS[-2][1][-1]] + width + pad
    fig.text((x0 + x1) / 2 / W, g_label.get_position()[1], g_label.get_text(), rotation=90, va="center", ha="center",
             fontsize=g_label.get_fontsize())
    for ax in axes:
        ax.patch.set_alpha(0.0)

    strip = draw_strip(fig, panels.column_spec(fig, xs[-1] + width + GUTTER, W - RIGHT, TOP, BOTTOM), rows, stack)
    wash_rows(fig, rows, stack, strip)
    handles, labels = key_handles()
    key = fig.legend(handles=handles, labels=labels, loc="lower left", bbox_to_anchor=(0.07 / W, 0.015 / H), ncol=8,
                     fontsize=5.4, frameon=False, handlelength=1.1, handletextpad=0.55, columnspacing=1.2,
                     borderpad=0.0, labelspacing=0.30, handler_map={tuple: HandlerTuple(ndivide=1, pad=0.0)})
    for t in key.get_texts():
        t.set_color("#555")
    panels.thin_xticks(fig, axes)
    style.save(fig, "fig04_readings_by_family", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
