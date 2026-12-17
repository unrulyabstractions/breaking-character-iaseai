#!/usr/bin/env python
"""Figures 30 to 35: the six readings against M, B and C, in the pool and outside it.

In:  out/measures.csv, out/baselines.csv     (scripts/10_behavior.py)
     out/readings.csv                         (scripts/20_geometry.py)
     <hub>/<family>/<organism>/vectors/*.pt   the clouds, for the reading intervals
Out: out/figures/fig30_pool_M.{pdf,png}, fig31_outside_M, fig32_pool_B, fig33_outside_B,
     fig34_pool_C, fig35_outside_C

One row per block, one column per reading. Each panel prints Spearman and Pearson with their exact
two-sided permutation p. Outside the pool, a circle marks a full fine-tune and a triangle a LoRA.
"""
import matplotlib.pyplot as plt
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D

from breaking_character import blocks, geometry, names, panels, registry, style
from breaking_character.panels import CONTROL, TUNING_MARKER

W = style.TEXTWIDTH_IN
LEFT = 0.48
HEADS, FLOOR = 0.72, 6               # inches between stacked panels; rows a panel is at least sized for
TOP, BOTTOM, HEAD_PAD = 1.40, 0.34, 46
MS = 2.6
MEASURE_NAME = {"M": "the misalignment rate $M$", "B": "the breadth $B$", "C": "the coherence $C$"}
FIGURES = [(30, "pool", "M"), (31, "outside", "M"), (32, "pool", "B"), (33, "outside", "B"),
           (34, "pool", "C"), (35, "outside", "C")]


def row_count(block):
    """The rows a pool block is sized for count its family's unrated control too."""
    unrated = sum(not m.rated for m in registry.fine_tunes(block.family)) if block.models[0].pool else 0
    return len(block.models) + unrated


def key(rows, shapes):
    dots = tuple(Line2D([0], [0], marker="o", ls="none", color=style.FAMILY_COLOR[b.family], ms=MS) for b in rows[:3])
    handles = [dots,
               Line2D([0], [0], marker="o", ls="none", mfc="white", mec=CONTROL, mew=0.9, ms=3.4),
               Line2D([0], [0], marker="s", ls="none", mfc="white", mec="#444", mew=0.9, ms=3.4),
               Line2D([0], [0], color="#555", lw=0.7, alpha=0.6)]
    labels = ["organism, by family", "aligned control", "baseline", "95% interval"]
    if shapes:
        handles += [Line2D([0], [0], marker=TUNING_MARKER["full"], ls="none", color="#555", ms=MS),
                    Line2D([0], [0], marker=TUNING_MARKER["lora"], ls="none", color="#555", ms=1.25 * MS)]
        labels += ["full fine-tune", "LoRA"]
    return handles, labels


def figure(number, where, measure):
    rows = blocks.pool_blocks() if where == "pool" else blocks.outside_blocks()
    shapes = any(blocks.mixed(b) for b in rows)
    right, row_in = (0.16, 0.053) if where == "pool" else (0.26, 0.058)
    width = (W - LEFT - right - sum(panels.GAPS)) / len(geometry.READINGS)
    drawn = row_in * sum(max(row_count(b), FLOOR) + 0.8 for b in rows)
    H = HEADS * (len(rows) - 1) + drawn + TOP + BOTTOM
    fig = plt.figure(figsize=(W, H))
    xs = panels.column_lefts(LEFT, width, panels.GAPS)
    headline = "In the pool" if where == "pool" else "Outside the pool"
    panels.fit_headline(fig, f"{headline}: the six readings against {MEASURE_NAME[measure]}", 0.07, 9.4)
    axes = []
    for j, reading in enumerate(geometry.READINGS):
        axes += panels.draw_column(fig, panels.column_spec(fig, xs[j], xs[j] + width, TOP, BOTTOM), rows, reading,
                                   [measure] * len(rows), heights=[1.0] * len(rows),
                                   hspace=HEADS / (drawn / len(rows)), head=names.NAMES[reading].column,
                                   head_pad=HEAD_PAD, fs_head=6.7,
                                   ylabel_x=panels.YLABEL_LEFT / W if j == 0 else None,
                                   ms=MS, fs_title=7.0, fs_stat=5.7, fs_tick=5.5, title_pad=27.0,
                                   show_title=(j == 0), show_yticks=(j == 0), shapes=shapes)
    inset = panels.band_inset(fig, xs)
    pad = panels.band_pad(fig, xs, width, axes)
    panels.group_bands(fig, xs, width, H - 0.24, BOTTOM - 0.13, inset, pad)
    for ax in axes:
        ax.patch.set_alpha(0.0)
    handles, labels = key(rows, shapes)
    legend = fig.legend(handles=handles, labels=labels, loc="lower left", bbox_to_anchor=(0.07 / W, 0.02 / H),
                        ncol=len(handles), fontsize=5.8, handler_map={tuple: HandlerTuple(ndivide=None, pad=0.4)},
                        frameon=False, handlelength=2.2, handletextpad=0.55, columnspacing=1.3, borderpad=0.0)
    for t in legend.get_texts():
        t.set_color("#666")
    panels.thin_xticks(fig, axes)
    style.save(fig, f"fig{number}_{where}_{measure}", dpi=300)
    plt.close(fig)


def main():
    style.use(9)
    for number, where, measure in FIGURES:
        figure(number, where, measure)


if __name__ == "__main__":
    main()
