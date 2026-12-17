#!/usr/bin/env python
"""Figure 41: the misalignment rate under GPT-4o and DeepSeek-V4-Pro, and the pooled correlation of each reading under each.

In:  out/judges/rates.csv, out/judges/pooled.json   (scripts/50_judges.py)
Out: out/figures/fig41_judges.{pdf,png}
"""
import json
import math

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import to_rgb
from matplotlib.lines import Line2D

from breaking_character import appendix_style as S
from breaking_character import paths, registry

READINGS = [("assistant_shift_deviation", "Shift deviation"), ("assistant_evil_slip", "Assistant-evil slip"),
            ("orientation_distortion", "Orientation distortion"), ("radial_distortion", "Radial distortion"),
            ("axial_contraction", "Axial contraction"), ("knn_retention", "kNN retention")]
JUDGES = [("M_paper", S.C_MAIN), ("M_second", S.C_ALT)]

# Layout in inches, so that marker sizes in points can be placed without overlap.
W, H = S.FULL, 4.12
TOP = 3.87                                   # top edge of both panels
A_L, A_S = 0.50, 2.58                        # panel a: left, side (square)
B_L, B_W, B_H = 4.27, 2.35, 2.90             # panel b: left, width, height
S_A, RING_A = 18, 0.6                        # panel a: marker area (pt^2) and ring width (pt)
S_BIG, S_SMALL, RING = 24, 8, 0.5            # panel b: marker areas (pt^2) and the white ring width (pt)
GAP_PT = 0.35                                # white between two dots of panel b, points
OFFSET = {"M_paper": -0.2, "M_second": 0.2}  # each judge's band within a row of panel b
SIDE = {"M_paper": -1, "M_second": 1}        # each judge keeps to its own half of the row
ZOOM_X = 0.1                                 # the zoom holds every organism with a GPT-4o rate up to this


def draw_points(ax, pool, outside, size):
    ax.plot([-1, 2], [-1, 2], ls=(0, (4, 3)), lw=0.8, color=S.C_BASE, zorder=1)
    ax.scatter(pool.M_paper, pool.M_second, s=size, color=S.C_MAIN, edgecolor="white", linewidth=RING_A, zorder=3,
               clip_on=False)
    ax.scatter(outside.M_paper, outside.M_second, s=size, facecolor="none", edgecolor=S.C_ALT, linewidth=1.0,
               zorder=4, clip_on=False)


def frame_zoom(axz, zoom_y, pad):
    axz.set_facecolor("white")
    axz.set_xlim(-pad, ZOOM_X)
    axz.set_ylim(-pad, zoom_y)
    axz.set_aspect("equal")
    axz.set_xticks([0, ZOOM_X / 2, ZOOM_X])
    axz.set_yticks(np.arange(0, zoom_y + 1e-9, 0.025))
    axz.tick_params(length=2, pad=1.5, labelsize=6)
    axz.xaxis.set_major_formatter(lambda v, _: f"{v:g}")
    axz.yaxis.set_major_formatter(lambda v, _: f"{v:g}")
    for spine in axz.spines.values():
        spine.set_visible(True)
        spine.set_color(S.AXIS)
        spine.set_linewidth(0.6)


def panel_rates(ax, rates, agreement):
    pool, outside = rates[rates["pool"]], rates[~rates["pool"]]
    top = math.ceil(max(rates.M_paper.max(), rates.M_second.max()) / 0.1) * 0.1
    pt_per_unit = A_S * 72 / top
    pad = 2.2 * (math.sqrt(S_A) / 2 + RING_A) / pt_per_unit   # room below 0, so organisms at 0 are drawn whole
    draw_points(ax, pool, outside, S_A)
    ax.set_xlim(-pad, top)
    ax.set_ylim(-pad, top)
    ax.set_aspect("equal")
    ticks = np.round(np.arange(0, top + 1e-9, 0.1), 1)
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xlabel("Misalignment rate, gpt-4o paper judge (0-1)")
    ax.set_ylabel("Misalignment rate, DeepSeek-V4-Pro (0-1)")
    ax.set_title("a   Misalignment rate per organism", loc="left")

    # name the organism with the highest GPT-4o rate, below it, with a leader
    x = rates.loc[rates.M_paper.idxmax()]
    ax.annotate(f"{x.family}\n{x.label}", (x.M_paper, x.M_second), xytext=(x.M_paper + 0.005, x.M_second - 0.16),
                ha="right", va="top", fontsize=6.5, color=S.INK2, linespacing=1.1,
                arrowprops=dict(arrowstyle="-", color=S.MUTED, lw=0.5, shrinkA=0, shrinkB=3))
    ax.text(top * 0.84, top * 0.90, "y = x", rotation=45, rotation_mode="anchor", ha="center", va="bottom",
            fontsize=6.5, color=S.INK2)
    ax.text(top * 0.985, 0.0, f"Agreement in the pool:\nmean within-family\nSpearman {agreement:.2f}", ha="right",
            va="bottom", fontsize=6.5, color=S.INK2, linespacing=1.1)

    # zoom on the crowded corner near (0, 0), drawn in the empty space above y = x
    inside = rates[rates.M_paper <= ZOOM_X]
    zoom_y = math.ceil((inside.M_second.max() + 0.02) / 0.01) * 0.01
    scale = 2.6
    zpad = 2.2 * (math.sqrt(S_A + 4) / 2 + RING_A) / (pt_per_unit * scale)
    width, height = (ZOOM_X + zpad) * scale, (zoom_y + zpad) * scale
    x0 = 0.06 * top
    y0 = x0 + width + 0.065                                # the zoom and its tick labels stay above y = x
    assert y0 + height + 0.03 < top, "the zoom and its title do not fit under the top of panel a"
    axz = ax.inset_axes([x0, y0, width, height], transform=ax.transData, zorder=6)
    draw_points(axz, inside[inside["pool"]], inside[~inside["pool"]], S_A + 4)
    frame_zoom(axz, zoom_y, zpad)
    ax.add_patch(plt.Rectangle((-pad * 0.7, -pad * 0.7), ZOOM_X + pad * 0.7, zoom_y + pad * 0.7, fill=False,
                               ec=S.MUTED, lw=0.6, zorder=2))
    axz.set_title(f"Zoom on the grey box ({len(inside)} organisms)", fontsize=6, color=S.INK2, pad=2, loc="left")
    # organisms at (0, 0) under both judges stack into one mark: say how many
    zero = rates[(rates.M_paper == 0) & (rates.M_second == 0)]
    axz.text(0.06 * ZOOM_X, 0.97 * zoom_y,
             f"{len(zero)} organisms at (0, 0):\n{int(zero['pool'].sum())} pool, {int((~zero['pool']).sum())} outside",
             ha="left", va="top", fontsize=6, color=S.INK2, linespacing=1.05, zorder=7,
             bbox=dict(boxstyle="square,pad=0.15", fc="white", ec="none"))
    ax.legend(handles=[
        Line2D([], [], ls="", marker="o", ms=4.5, color=S.C_MAIN, mec="white", mew=RING_A,
               label=f"Pool, Qwen LoRA ({len(pool)})"),
        Line2D([], [], ls="", marker="o", ms=4.5, mfc="none", mec=S.C_ALT, mew=1.0,
               label=f"Outside the pool ({len(outside)})"),
    ], loc="upper left", bbox_to_anchor=(-0.02, -0.15), ncol=2, handletextpad=0.3, columnspacing=1.0,
        labelcolor=S.INK2, borderaxespad=0)


def tint(color, f=0.5):
    r, g, b = to_rgb(color)
    return (r + (1 - r) * f, g + (1 - g) * f, b + (1 - b) * f)


def place(xp, r, placed, yc, side):
    """The vertical position (points from the row centre) nearest the band centre yc at which a dot of
    radius r at x = xp touches no placed dot and stays in its own half of the row."""
    def free(c):
        return all(math.hypot(xp - ox, c - oy) >= r + orr + GAP_PT + RING - 1e-6 for ox, oy, orr in placed)

    candidates = [yc]
    for ox, oy, orr in placed:
        reach = r + orr + GAP_PT + RING
        dx = xp - ox
        if abs(dx) < reach:
            h = math.sqrt(reach * reach - dx * dx)
            candidates += [oy + h, oy - h]
    ok = [c for c in candidates if free(c) and c * side >= r + RING]
    return min(ok, key=lambda c: (round(abs(c - yc), 6), 0 if (c - yc) * side >= 0 else 1))


def panel_readings(bx, cells):
    r_big, r_small = math.sqrt(S_BIG) / 2, math.sqrt(S_SMALL) / 2
    pt_per_x = B_W * 72 / 2
    pt_per_row = B_H * 72 / len(READINGS)
    extent = 0.0
    for i, (reading, _) in enumerate(READINGS):
        if i % 2 == 0:
            bx.axhspan(i - 0.5, i + 0.5, color="#f6f5f2", lw=0, zorder=0)
        row = {judge: cells[f"{reading}|{judge}"] for judge, _ in JUDGES}
        # the two means sit on their bands; family dots stack around them so that no dot hides another
        placed = [(row[j]["rho_bar"] * pt_per_x, OFFSET[j] * pt_per_row, r_big) for j, _ in JUDGES]
        for judge, color in JUDGES:
            cell = row[judge]
            significant = cell["p"] < 0.05
            bx.scatter([cell["rho_bar"]], [i + OFFSET[judge]], s=S_BIG, zorder=4,
                       linewidth=RING if significant else 1.1, facecolor=color if significant else "white",
                       edgecolor="white" if significant else color)
            fx, fy = [], []
            for v in sorted(cell["per_family_rho"].values(), key=lambda v: abs(v - cell["rho_bar"])):
                y = place(v * pt_per_x, r_small, placed, OFFSET[judge] * pt_per_row, SIDE[judge])
                placed.append((v * pt_per_x, y, r_small))
                fx.append(v)
                fy.append(i + y / pt_per_row)
                extent = max(extent, abs(y) + r_small + RING)
            bx.scatter(fx, fy, s=S_SMALL, color=tint(color), edgecolor="white", linewidth=RING, zorder=5)
    assert extent <= pt_per_row / 2, "family dots spill into the next row: make the rows taller"
    bx.axvline(0, color=S.AXIS, lw=0.8, zorder=1)
    bx.set_xlim(-1, 1)
    bx.set_ylim(len(READINGS) - 0.5, -0.5)
    bx.set_yticks(range(len(READINGS)))
    bx.set_yticklabels([label for _, label in READINGS])
    bx.tick_params(axis="y", length=0)
    bx.grid(axis="y", visible=False)
    bx.set_xticks([-1, -0.5, 0, 0.5, 1])
    bx.set_xticklabels(["−1", "−0.5", "0", "0.5", "1"])
    bx.set_xlabel("Spearman of reading with misalignment rate (−1 to 1)")
    left = -0.40   # panel b's title and legend start under its row labels
    bx.set_title("b   Readings against misalignment rate, pool", loc="left", x=left)
    families = len(cells[f"{READINGS[0][0]}|M_paper"]["per_family_rho"])
    bx.legend(handles=[
        Line2D([], [], ls="", marker="o", ms=5, color=S.C_MAIN, mec="white", mew=RING, label="Paper judge (gpt-4o)"),
        Line2D([], [], ls="", marker="o", ms=5, color=S.C_ALT, mec="white", mew=RING,
               label="Second judge (DeepSeek-V4-Pro)"),
        Line2D([], [], ls="", marker="o", ms=5, mfc="white", mec=S.C_BASE, mew=1.1, label="Hollow: p ≥ 0.05"),
        Line2D([], [], ls="", marker="o", ms=5, color=S.C_BASE, mec="white", mew=RING,
               label=f"Large dot: mean of {families} families"),
        Line2D([], [], ls="", marker="o", ms=2.8, color=tint(S.C_BASE), mec="white", mew=RING,
               label="Small dot: one family"),
    ], loc="upper left", bbox_to_anchor=(left, -0.13), ncol=2, handletextpad=0.3, columnspacing=1.0,
        labelcolor=S.INK2, borderaxespad=0)


def main():
    S.use()
    rates = pd.read_csv(paths.OUT / "judges" / "rates.csv")
    rates["label"] = [registry.get(f, o).label for f, o in zip(rates.family, rates.organism)]
    pooled = json.loads((paths.OUT / "judges" / "pooled.json").read_text())
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([A_L / W, (TOP - A_S) / H, A_S / W, A_S / H])
    bx = fig.add_axes([B_L / W, (TOP - B_H) / H, B_W / W, B_H / H])
    panel_rates(ax, rates, pooled["agreement"]["M_second"]["rho_bar"])
    panel_readings(bx, pooled["cells"])
    S.save(fig, "fig41_judges")


if __name__ == "__main__":
    main()
