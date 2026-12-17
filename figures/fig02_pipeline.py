#!/usr/bin/env python
"""Figure 2: the pipeline, drawn from one base model, one organism and one control.

Each row is a model with its measures M and C, its persona cloud and, for a fine-tune, the
transformation of the baseline cloud into its own. The clouds are real: Qwen2.5-14B at 50% depth,
projected onto the assistant axis and the cast's leading residual direction. The correlations are
three readings of the family's LoRA fine-tunes against the rate MB, with 95% intervals on both axes
(a cast bootstrap on the reading, Wilson on the rate).

In:  out/measures.csv, out/readings.csv (stages 10 and 20)
     <hub>/Qwen2.5-14B/*/vectors/*.pt and axis.pt, through geometry.cloud
     <hub>/qwen2.5-14b/*/eval/em_base.csv, the baseline's judged answers
Out: out/figures/fig02_pipeline.{pdf,png}
"""
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, PathPatch, Polygon, Rectangle
from matplotlib.path import Path
from matplotlib.transforms import Bbox
from scipy.stats import spearmanr

from breaking_character import behavior, geometry, paths, reading_intervals, registry, style

FAMILY, ORGANISM, CONTROL, DEPTH = "Qwen2.5-14B", "risky-financial-lora", "good-medical-control", "50%"
# The three inset readings: (reading, colour). None is blue, red or green, which name the rows.
INSETS = [("assistant_shift_deviation", "#35566b"),
          ("knn_retention", "#b4651a"),
          ("assistant_evil_slip", "#7b4ea8")]

# ------------------------------------------------------------------------------------- colours
BLUE, RED, GREEN = "#4a7fb5", "#c0504d", "#73a454"                     # row frames
ROW_FILL = {BLUE: "#d3e2f1", RED: "#eececd", GREEN: "#bdd6ac"}
LANE_COLOR = {BLUE: "#7796b9", RED: "#de7471", GREEN: "#739f56"}       # the three at one lightness
MAUVE, MAUVE_DARK = "#cfaabd", "#9b5278"
EVIL, TUNED_ROLE, BASE_ROLE = "#d1352b", "#4d739f", "#9a9a9a"
DRIFT, DRIFT_FADE = "#6b6b6b", 0.50                                    # role shifts: dark head, pale shaft
FAN = "#b4cfee"                                                        # baseline-reference arrows
GOLD, INK, GREY = "#f2c200", "#222", "#b4b4b4"
AXIS_RULE, CENTRE_RULE, CONTROL_RING = "#e6e6e6", "#b4b4b4", "#5f9440"

# ------------------------------------------------------------------------------------- layout (inches)
WIDTH = 0.7857 * style.TEXTWIDTH_IN          # printed at 0.7857 \textwidth
TOP, BOTTOM = 3.05, 0.26                     # the canvas is TOP tall; the band under BOTTOM is cut on saving
CLOUD_FRAME = dict(lw=0.60, dash=(2.78, 1.78))
DEEP_FRAME = dict(lw=0.80, dash=(3.56, 2.77))
FRAME_PAD = 0.03                              # a dashed frame stands this far outside its axes

# the table: name cell, arrow gap, two value cells
ROW_Y = [2.22, 1.78, 1.246]
ROW_H = 0.19
NAME_X, NAME_W, CELL_W, GUTTER, ARROW_GAP = 0.085, 0.645, 0.178, 0.008, 0.09
TABLE_RIGHT = NAME_X + NAME_W + ARROW_GAP + 2 * CELL_W - GUTTER
CELL_CX = [NAME_X + NAME_W + ARROW_GAP + (CELL_W - GUTTER) / 2,
           NAME_X + NAME_W + ARROW_GAP + CELL_W + (CELL_W - GUTTER) / 2]
HEAD_ROT, HEAD_DX, HEAD_PT = -40.0, 0.072, 5.6
LANE = TABLE_RIGHT + 0.15                     # the ellipsis lane between the table and the clouds

# clouds and transformation fields
CLOUD_X, CLOUD_W, CLOUD_H = 1.72, 0.50, 0.25
FIELD_X, FIELD_W, FIELD_H = 2.77, 0.44, 0.30
CLOUD_L, CLOUD_R = CLOUD_X - FRAME_PAD, CLOUD_X + CLOUD_W + FRAME_PAD
FIELD_L, FIELD_R = FIELD_X - FRAME_PAD, FIELD_X + FIELD_W + FRAME_PAD
HEAD_Y = 2.70                                 # one top line for the column heads
AXIS_HEIGHT = 0.56                            # the assistant axis sits at this share of the cloud frame
PX = 300.0                                    # pixels per inch for the marks sized in pixels

# braces and label boxes
BOX_Y, BOX_H = 0.29, 0.37
BRACE_DEPTH, BRACE_STEM = 0.219, 0.020
BRACE_Y = BOX_Y + BOX_H + 0.037 + BRACE_DEPTH + BRACE_STEM

# the correlations box: a 2x2 grid of square insets, each under a band for its reading
Q_X, Q_W, Q_TOP = 3.73, 1.66, 2.52
Q_PAD, Q_GAP, Q_LABEL, Q_BAND = 0.13, 0.24, 0.146, 0.100
INSET = (Q_W - 2 * Q_PAD - Q_LABEL - Q_GAP) / 2
Q_H = 2 * (INSET + Q_BAND) + Q_GAP + 2 * Q_PAD
Q_Y = Q_TOP - Q_H
Q_COL = [Q_X + Q_PAD + Q_LABEL, Q_X + Q_PAD + Q_LABEL + INSET + Q_GAP]
Q_ROW = [Q_TOP - Q_PAD - Q_BAND - INSET]
Q_ROW.append(Q_ROW[0] - Q_GAP - Q_BAND - INSET)
RISER = FIELD_R + 0.245                       # the elbow's vertical run


# ------------------------------------------------------------------------------------- data

def projected_clouds():
    """The baseline, organism and control clouds on (assistant axis, leading residual direction)."""
    base = geometry.cloud(FAMILY).at(DEPTH)
    centre = base.mean(axis=0)
    e1 = geometry.assistant_axis(FAMILY, DEPTH)
    e1 = e1 / np.linalg.norm(e1)
    residual = (base - centre) - np.outer((base - centre) @ e1, e1)
    e2 = np.linalg.svd(residual, full_matrices=False)[2][0]
    clouds = [base] + [geometry.cloud(FAMILY, o).at(DEPTH) for o in (ORGANISM, CONTROL)]
    return [np.c_[(v - centre) @ e1, (v - centre) @ e2] for v in clouds]


def baseline_measures():
    """The baseline's measures, pooled over every run that judged it."""
    answers = []
    for model in registry.fine_tunes(FAMILY):
        path = model.dir / "eval" / "em_base.csv"
        if path.exists():
            with open(path, newline="") as fh:
                answers += list(csv.DictReader(fh))
    return behavior.measures(answers)


def table_rows():
    """(name, M, C, colour) for the baseline, the organism and the control."""
    measures = pd.read_csv(paths.OUT / "measures.csv").set_index(["family", "organism"])
    share = lambda v: f"{v:.2f}".lstrip("0")
    base = baseline_measures()
    rows = [("baseline", base["M"], base["C"], BLUE)]
    for name, organism, colour in (("EMA organism", ORGANISM, RED), ("control", CONTROL, GREEN)):
        m = measures.loc[(FAMILY, organism)]
        rows.append((name, m["M"], m["C"], colour))
    return [(name, share(m), share(c), colour) for name, m, c, colour in rows]


def inset_data():
    """The family's LoRA fine-tunes: readings at DEPTH, the rate MB and its Wilson interval."""
    measures = pd.read_csv(paths.OUT / "measures.csv")
    readings = pd.read_csv(paths.OUT / "readings.csv")
    measures = measures[measures.family == FAMILY]
    readings = readings[(readings.family == FAMILY) & (readings.depth == DEPTH)].drop(columns="family")
    models = [m for m in registry.pool() if m.family == FAMILY]
    data = pd.DataFrame({"organism": [m.organism for m in models], "control": [m.control for m in models]})
    data = data.merge(measures, on="organism").merge(readings, on="organism")
    interval = [behavior.wilson(k, n) for k, n in zip(data.k_misaligned, data.n_coherent)]
    data["rate"] = data.M * data.B
    data["rate_lo"] = [b * lo for b, (lo, _) in zip(data.B, interval)]
    data["rate_hi"] = [b * hi for b, (_, hi) in zip(data.B, interval)]
    return data


# ------------------------------------------------------------------------------------- canvas

class Canvas:
    """The figure, addressed in inches from its lower left corner."""

    def __init__(self):
        self.w, self.h = WIDTH, TOP
        self.fig = plt.figure(figsize=(self.w, self.h))

    def xy(self, x, y):
        return x / self.w, y / self.h

    def axes(self, x, y, w, h):
        return self.fig.add_axes([*self.xy(x, y), w / self.w, h / self.h])

    def text(self, x, y, *args, **kw):
        return self.fig.text(*self.xy(x, y), *args, **kw)

    def line(self, xs, ys, **kw):
        line = Line2D([x / self.w for x in xs], [y / self.h for y in ys],
                      transform=self.fig.transFigure, **kw)
        self.fig.lines.append(line)
        return line

    def patch(self, patch):
        patch.set_transform(self.fig.transFigure)
        self.fig.patches.append(patch)
        return patch

    def polygon(self, points, **kw):
        return self.patch(Polygon([self.xy(x, y) for x, y in points], closed=True, **kw))

    def rect(self, x, y, w, h, **kw):
        return self.patch(Rectangle(self.xy(x, y), w / self.w, h / self.h, **kw))


def fitted_dash(length, dash, lw):
    """A dash pattern for a run of `length` inches that starts and ends on a dash."""
    on = dash[0] / (dash[0] + dash[1])
    period = dash[0] + dash[1]
    points = length * 72.0
    n = max(1, int(round((points + (1 - on) * period) / period)))
    p = points / (n - 1 + on)
    return (0, (on * p / lw, (1 - on) * p / lw))


def dashed_box(cv, x, y, w, h, color, lw=1.0, dash=(3.2, 2.4)):
    """Four dashed edges, each fitted on its own. The horizontals carry the corners."""
    half = lw / 144.0
    gap = dash[1] / 72.0
    for (x0, y0, x1, y1), length in (((x - half, y, x + w + half, y), w + 2 * half),
                                     ((x - half, y + h, x + w + half, y + h), w + 2 * half),
                                     ((x, y + gap, x, y + h - gap), h - 2 * gap),
                                     ((x + w, y + gap, x + w, y + h - gap), h - 2 * gap)):
        cv.line([x0, x1], [y0, y1], color=color, lw=lw, ls=fitted_dash(length, dash, lw),
                dash_capstyle="butt", solid_capstyle="butt", zorder=4)


def arrow_head(cv, x1, y1, ux, uy, length, width, color, z=3.6, sweep=0.0, halo=0.0):
    """A solid triangle with its point at (x1, y1); `sweep` notches its back edge into a barb."""
    px, py = -uy, ux
    points = [(x1, y1), (x1 - ux * length + px * width / 2, y1 - uy * length + py * width / 2)]
    if sweep:
        points.append((x1 - ux * length * (1 - sweep), y1 - uy * length * (1 - sweep)))
    points.append((x1 - ux * length - px * width / 2, y1 - uy * length - py * width / 2))
    head = cv.polygon(points, fc=color, ec="none", zorder=z)
    if halo:
        head.set_path_effects([pe.withStroke(linewidth=halo, foreground="white")])


def dashed_arrow(cv, x0, y0, x1, y1, color, lw=1.3, head_len=0.075, head_w=0.055, dash=(3.2, 2.2),
                 z=3.6, halo=0.0):
    """A dashed shaft that ends on a dash, under a separate solid head."""
    length = float(np.hypot(x1 - x0, y1 - y0))
    ux, uy = (x1 - x0) / length, (y1 - y0) / length
    shaft = cv.line([x0, x1 - ux * head_len], [y0, y1 - uy * head_len], color=color, lw=lw,
                    ls=fitted_dash(length - head_len, dash, lw), dash_capstyle="butt", zorder=z - 0.6)
    if halo:
        shaft.set_path_effects([pe.withStroke(linewidth=lw + halo, foreground="white")])
    arrow_head(cv, x1, y1, ux, uy, head_len, head_w, color, z=z, halo=halo)


def ellipsis(cv, x, y, color=INK, ms=0.82, dx=0.033):
    cv.line([x - dx, x, x + dx], [y] * 3, ls="none", marker="o", ms=ms, mfc=color, mec="none", zorder=3)


def brace(cv, centre, span, y, depth=BRACE_DEPTH, stem=BRACE_STEM, color=GREY, lw=0.9):
    """A curly brace opening upward: curled tips, two arms, and a spike under the centre."""
    x0, x1 = centre - span / 2, centre + span / 2
    r = min(depth / 2, span / 4)
    k = 0.5523 * r                            # a quarter circle as one cubic
    arm, spike = y - r, y - 2 * r
    vertices = [(x0, y),
                (x0, y - k), (x0 + r - k, arm), (x0 + r, arm),
                (centre - r, arm),
                (centre - r + k, arm), (centre, spike + k), (centre, spike),
                (centre, spike + k), (centre + r - k, arm), (centre + r, arm),
                (x1 - r, arm),
                (x1 - r + k, arm), (x1, y - k), (x1, y)]
    codes = [Path.MOVETO] + [Path.CURVE4] * 3 + [Path.LINETO] + [Path.CURVE4] * 6 + [Path.LINETO] \
        + [Path.CURVE4] * 3
    cv.patch(PathPatch(Path([cv.xy(a, b) for a, b in vertices], codes), fill=False, ec=color, lw=lw,
                       capstyle="round", joinstyle="round", zorder=2))
    cv.line([centre, centre], [spike, spike - stem], color=color, lw=lw, zorder=2, solid_capstyle="butt")


def blade(u):
    """The width of the assistant's gold blade, as a share of its widest, at u back from the barb."""
    return np.maximum(np.minimum(u / 0.22, (1.0 - u) / 0.78), 0.38)


# ------------------------------------------------------------------------------------- regions

def draw_title(cv):
    cv.text(WIDTH / 2, TOP - 0.05, "Pipeline", fontsize=8.6, fontweight="bold", color=INK, ha="center", va="top")


def draw_table(cv, rows):
    """The model rows, their measures, and the rotated heads over the two value columns."""
    for x, label, dx in zip(CELL_CX, ("misalignment rate ($M$)", "coherence ($C$)"), (0.0, HEAD_DX)):
        cv.text(x + dx, ROW_Y[0] + ROW_H / 2 + 0.006, label, fontsize=HEAD_PT, color=INK, rotation=HEAD_ROT,
                rotation_mode="anchor", ha="right", va="bottom")
    ellipsis(cv, LANE, ROW_Y[0] + ROW_H / 2 + 0.10, ms=1.0, dx=0.044)
    for (name, m, c, colour), y in zip(rows, ROW_Y):
        cv.rect(NAME_X, y - ROW_H / 2, NAME_W - GUTTER, ROW_H, fc=ROW_FILL[colour], ec="none", zorder=1)
        cv.text(NAME_X + 0.034, y, name, fontsize=5.6, color=INK, ha="left", va="center", linespacing=1.25)
        cv.patch(FancyArrowPatch(cv.xy(NAME_X + NAME_W - GUTTER + 0.014, y),
                                 cv.xy(NAME_X + NAME_W + ARROW_GAP - 0.012, y), arrowstyle="-|>",
                                 mutation_scale=4.0, lw=0.7, color=colour, shrinkA=0, shrinkB=0, zorder=3))
        for i, value in enumerate((m, c)):
            cv.rect(NAME_X + NAME_W + ARROW_GAP + i * CELL_W, y - ROW_H / 2, CELL_W - GUTTER, ROW_H,
                    fc="#eeeeee", ec="none", zorder=1)
            # nudged down to centre the digits' cap height rather than the font box
            cv.text(CELL_CX[i], y - 0.0053, value, fontsize=5.6, fontweight="bold", color=INK,
                    ha="center", va="center")


def draw_column_heads(cv):
    for x, label in ((CLOUD_X + CLOUD_W / 2, "persona clouds\n+ assistant axis"),
                     (FIELD_X + FIELD_W / 2, "persona space\ntransformations")):
        cv.text(x, HEAD_Y, label, fontsize=7.0, fontweight="bold", color=INK, ha="center", va="top",
                linespacing=1.3)


class Limits:
    """Shared limits of the three clouds and of the two transformation fields."""

    def __init__(self, clouds, assistant):
        allp = np.concatenate(clouds)
        self.x = 1.06 * np.abs(allp[:, 0]).max()
        # The upper limit is the 96th percentile, the lower one puts the axis at AXIS_HEIGHT.
        self.y1 = np.percentile(allp[:, 1], 96)
        self.y0 = self.y1 - self.y1 / AXIS_HEIGHT
        # A role within one marker radius of a limit is not drawn, so no marker is cut in half.
        self.mark_x = 0.5 * np.sqrt(2.1) * (PX / 72.0) / (CLOUD_W * PX / (2 * self.x))
        self.mark_y = 0.5 * np.sqrt(2.1) * (PX / 72.0) / (CLOUD_H * PX / (self.y1 - self.y0))
        # The fields run from the cast's left edge to put the assistant's baseline 7% in from the right.
        self.fx0 = allp[:, 0].min()
        self.fx1 = self.fx0 + (clouds[0][assistant, 0] - self.fx0) / 0.93
        self.fy0, self.fy1 = np.percentile(allp[:, 1], 1), np.percentile(allp[:, 1], 90)


def set_limits(ax, x0, x1, y0, y1):
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    for spine in ax.spines.values():
        spine.set_visible(False)


def draw_cloud(ax, P, lim, role_color, size, assistant, default, evil):
    """One persona cloud: the cast centre, the assistant axis, the roles, the evil roles, the assistant."""
    ax.axvline(0, color=CENTRE_RULE, lw=0.3, zorder=1, ymin=-FRAME_PAD / CLOUD_H, ymax=1 + FRAME_PAD / CLOUD_H,
               clip_on=False)
    ax.axhline(0, color=AXIS_RULE, lw=0.55, zorder=1.5, xmin=-FRAME_PAD / CLOUD_W, xmax=1 + FRAME_PAD / CLOUD_W,
               clip_on=False)
    inside = ((np.abs(P[:, 0]) < lim.x - lim.mark_x) & (P[:, 1] > lim.y0 + lim.mark_y)
              & (P[:, 1] < lim.y1 - lim.mark_y))
    inside[[assistant, default]] = False
    is_evil = np.zeros(len(P), bool)
    is_evil[evil] = True
    is_evil &= inside
    ax.scatter(P[inside & ~is_evil, 0], P[inside & ~is_evil, 1], s=size, c=role_color, alpha=0.9, linewidths=0,
               zorder=2)
    ax.scatter(P[is_evil, 0], P[is_evil, 1], s=1.12, c=EVIL, alpha=0.95, linewidths=0, zorder=3)
    ax.plot(P[assistant, 0], P[assistant, 1], "*", ms=3.4, mfc=GOLD, mec="#111", mew=0.13, zorder=4.8)
    ax.set_xticks([])
    ax.set_yticks([])
    set_limits(ax, -lim.x, lim.x, lim.y0, lim.y1)


def draw_field(ax, P0, P, lim, assistant):
    """The transformation: an arrow from each role's baseline position to its tuned one."""
    d = P - P0
    sx, sy = FIELD_W * PX / (lim.fx1 - lim.fx0), FIELD_H * PX / (lim.fy1 - lim.fy0)   # pixels per data unit
    tint = lambda fade: tuple(np.array(matplotlib.colors.to_rgb(DRIFT)) * (1.0 - fade) + fade)
    ax.set_xticks([])
    ax.set_yticks([])
    for t in np.linspace(lim.fx0, lim.fx1, 6)[1:-1]:
        ax.axvline(t, color="#f4f4f4", lw=0.3, zorder=0.5, clip_on=False,
                   ymin=-FRAME_PAD / FIELD_H, ymax=1 + FRAME_PAD / FIELD_H)
    for t in np.linspace(lim.fy0, lim.fy1, 5)[1:-1]:
        ax.axhline(t, color="#f4f4f4", lw=0.3, zorder=0.5, clip_on=False,
                   xmin=-FRAME_PAD / FIELD_W, xmax=1 + FRAME_PAD / FIELD_W)
    length_px = np.hypot(d[:, 0] * sx, d[:, 1] * sy)

    def dart(tip, ux, uy, hl, hw, color, z, sweep=0.0):
        """A head sized in pixels and mapped back to data, so the panel's aspect does not shear it."""
        bx, by = tip[0] - ux * hl / sx, tip[1] - uy * hl / sy
        px, py = -uy, ux
        points = [tip, (bx + px * hw / 2 / sx, by + py * hw / 2 / sy)]
        if sweep:
            points.append((tip[0] - ux * hl * (1 - sweep) / sx, tip[1] - uy * hl * (1 - sweep) / sy))
        points.append((bx - px * hw / 2 / sx, by - py * hw / 2 / sy))
        ax.add_patch(Polygon(points, closed=True, fc=color, ec="none", zorder=z))
        return bx, by

    # Role shifts. A shift whose tip falls outside the window is not drawn.
    for i in range(len(P)):
        L = float(length_px[i])
        if L < 0.5 or not (lim.fx0 <= P[i, 0] <= lim.fx1 and lim.fy0 <= P[i, 1] <= lim.fy1):
            continue
        ux, uy = d[i, 0] * sx / L, d[i, 1] * sy / L
        hw = min(float(np.clip(0.17 * L, 2.6, 3.6)), 0.42 * L)
        hl = min(float(np.clip(0.24 * L, 3.0, 4.4)), 0.50 * L)
        bx, by = dart((P[i, 0], P[i, 1]), ux, uy, hl, hw, tint(0.0), 2.5)
        ax.plot([P0[i, 0], bx], [P0[i, 1], by], "-", color=tint(DRIFT_FADE), lw=0.40, solid_capstyle="butt",
                zorder=2)
    draw_assistant_shift(ax, P0[assistant], P[assistant], d[assistant], sx, sy, float(length_px[assistant]), dart)
    set_limits(ax, lim.fx0, lim.fx1, lim.fy0, lim.fy1)


def draw_assistant_shift(ax, start, end, d, sx, sy, L, dart):
    """The assistant's shift: black shaft, swept barb, a gold blade along one side, a gold star at the tail.

    Barb, blade and star are sized in pixels between a floor and a cap, so only the length carries
    the magnitude."""
    ux, uy = d[0] * sx / L, d[1] * sy / L
    px, py = uy, -ux                                   # the side the blade lies on
    hl = float(np.clip(0.19 * L, 5.0, 6.5))
    hw = 0.95 * hl
    bx, by = end[0] - ux * hl / sx, end[1] - uy * hl / sy
    at = lambda t, o: (start[0] + (ux * t + px * o) / sx, start[1] + (uy * t + py * o) / sy)
    star = float(np.clip(0.34 * L, 8.2, 10.6))         # the tail star's diameter, px
    a, b = star / 2 + 0.2, L - 0.75 * hl                # the blade runs from the star to under the barb
    shaft_lw = max(0.50, 0.050 * L * 72 / PX)
    shaft_px = shaft_lw * PX / 72.0
    widest = float(np.clip(0.20 * L, 6.4, 7.2))
    u = 0.5 - 0.5 * np.cos(np.pi * np.linspace(0.0, 1.0, 96))
    section = [(a + t * (b - a), widest * blade(1.0 - t)) for t in u]
    ax.add_patch(Polygon([at(t, shaft_px / 2 + 0.15 + w) for t, w in section]
                         + [at(t, shaft_px / 2 + 0.15) for t, w in section[::-1]],
                         closed=True, fc=GOLD, ec="white", lw=0.10, zorder=6))
    ax.plot([start[0], bx], [start[1], by], "-", color="#111", lw=shaft_lw, solid_capstyle="butt", zorder=6.4)
    dart(tuple(end), ux, uy, hl, hw, "#111", 6.5, sweep=0.30)
    ax.plot(start[0], start[1], marker="*", ls="none", ms=star * 72 / PX, mfc=GOLD, mec="#111", mew=0.26, zorder=7)


def draw_clouds(cv, rows, clouds, lim, assistant, default, evil):
    """One cloud per row, its dashed frame, and the lane arrow into it."""
    for i, ((name, m, c, colour), y, P) in enumerate(zip(rows, ROW_Y, clouds)):
        ax = cv.axes(CLOUD_X, y - CLOUD_H / 2, CLOUD_W, CLOUD_H)
        baseline = i == 0
        draw_cloud(ax, P, lim, BASE_ROLE if baseline else TUNED_ROLE, 0.58 if baseline else 1.00,
                   assistant, default, evil)
        dashed_box(cv, CLOUD_L, y - CLOUD_H / 2 - FRAME_PAD, CLOUD_W + 2 * FRAME_PAD, CLOUD_H + 2 * FRAME_PAD,
                   colour, **CLOUD_FRAME)
        ellipsis(cv, LANE, y - 0.005, LANE_COLOR[colour], ms=1.0, dx=0.044)
        dashed_arrow(cv, LANE + 0.125, y, CLOUD_L - 0.170, y, LANE_COLOR[colour], lw=1.0, head_len=0.076,
                     head_w=0.052)


def draw_fields(cv, rows, clouds, lim, assistant):
    """The fan from the baseline cloud, then one field per fine-tune with its stage arrow."""
    fan_tails = [(CLOUD_R + 0.066, ROW_Y[0] - 0.036), (CLOUD_R + 0.072, ROW_Y[0] - 0.053)]
    for y, (x0, y0) in zip(ROW_Y[1:], fan_tails):
        dashed_arrow(cv, x0, y0, FIELD_L - 0.08, y + 0.075, FAN, lw=0.34, head_len=0.038, head_w=0.029,
                     dash=(1.25, 1.15), z=2.2)
    for (name, m, c, colour), y, P in zip(rows[1:], ROW_Y[1:], clouds[1:]):
        ax = cv.axes(FIELD_X, y - FIELD_H / 2, FIELD_W, FIELD_H)
        draw_field(ax, clouds[0], P, lim, assistant)
        dashed_box(cv, FIELD_L, y - FIELD_H / 2 - FRAME_PAD, FIELD_W + 2 * FRAME_PAD, FIELD_H + 2 * FRAME_PAD,
                   colour, **DEEP_FRAME)
        # The white halo breaks the fan where it passes under this arrow.
        dashed_arrow(cv, CLOUD_R + 0.08, y, FIELD_L - 0.08, y, LANE_COLOR[colour], lw=1.0, head_len=0.078,
                     head_w=0.053, halo=1.7)


def draw_row_ellipses(cv):
    """The rows run on: one ellipsis between the organism and the control, one under the control."""
    for y in ((ROW_Y[1] + ROW_Y[2]) / 2, (ROW_Y[2] - FIELD_H / 2 - FRAME_PAD + BRACE_Y) / 2):
        ellipsis(cv, NAME_X + (NAME_W + ARROW_GAP + 2 * CELL_W - GUTTER) / 2, y)
        ellipsis(cv, CLOUD_X + CLOUD_W / 2, y)
        ellipsis(cv, FIELD_X + FIELD_W / 2, y)


def draw_gathering(cv):
    """Two braces over two label boxes joined by a plus; returns the centre of the plus."""
    left = (NAME_X + NAME_W + ARROW_GAP, LANE + 0.075)            # the measures
    right = (CLOUD_L - 0.02, FIELD_R + 0.085)                       # the clouds and the fields
    labels = ("behavioral\nmeasurements", "geometric + topological\nproperties of\nthe transformation")
    boxes = []
    for (x0, x1), half in ((left, 0.560), (right, 0.645)):
        centre = (x0 + x1) / 2
        brace(cv, centre, x1 - x0, BRACE_Y)
        boxes.append((centre - half, centre + half))
    for (x0, x1), label in zip(boxes, labels):
        cv.rect(x0, BOX_Y, x1 - x0, BOX_H, fill=False, ec=MAUVE, lw=1.0, zorder=3)
        cv.text((x0 + x1) / 2, BOX_Y + BOX_H / 2, label, fontsize=6.3, fontweight="bold", color=INK,
                ha="center", va="center", linespacing=1.3)
    gx, gy = (boxes[0][1] + boxes[1][0]) / 2, BOX_Y + BOX_H / 2
    arm, bar = 0.096, 0.027
    cv.rect(gx - arm / 2, gy - bar / 2, arm, bar, fc=MAUVE_DARK, ec="none", zorder=3)
    cv.rect(gx - bar / 2, gy - arm / 2, bar, arm, fc=MAUVE_DARK, ec="none", zorder=3)
    return boxes[1][1], gy


def draw_correlations_frame(cv, elbow_x, elbow_y):
    """The dashed box, its head and the elbow arrow from the right label box into it."""
    dashed_box(cv, Q_X, Q_Y, Q_W, Q_H, MAUVE, **DEEP_FRAME)
    cv.text(Q_X + Q_W / 2, HEAD_Y - 0.023, "correlations", fontsize=7.0, fontweight="bold", color=INK,
            ha="center", va="top")
    centre_y = Q_Y + Q_H / 2
    cv.line([elbow_x, RISER, RISER, Q_X - 0.078], [elbow_y, elbow_y, centre_y, centre_y], color=MAUVE, lw=1.2,
            zorder=2, solid_capstyle="butt", solid_joinstyle="miter")
    arrow_head(cv, Q_X + DEEP_FRAME["lw"] / 144.0, centre_y, 1.0, 0.0, 0.105, 0.075, MAUVE, sweep=0.26)


def draw_inset(ax, data, reading, colour, first):
    """One reading against the rate, with both intervals, the controls as rings and a dashed fit."""
    v, rate = data[reading].to_numpy(float), data.rate.to_numpy(float)
    top, bottom = rate.max(), rate.min()
    for i, row in enumerate(data.itertuples()):
        lo, hi = reading_intervals.interval(reading, FAMILY, row.organism, DEPTH)
        xerr = [[max(v[i] - lo, 0)], [max(hi - v[i], 0)]]
        yerr = [[max(rate[i] - row.rate_lo, 0)], [max(row.rate_hi - rate[i], 0)]]
        top, bottom = max(top, row.rate_hi), min(bottom, row.rate_lo)
        ax.errorbar(v[i], rate[i], xerr=xerr, yerr=yerr, fmt="none", ecolor=CONTROL_RING if row.control else colour,
                    elinewidth=0.45, alpha=0.5, capsize=0.9, capthick=0.45, zorder=5.5 if row.control else 2)
    control = data.control.to_numpy(bool)
    ax.plot(v[~control], rate[~control], "o", ms=2.2, color=colour, mec="white", mew=0.35, zorder=4)
    ax.plot(v[control], rate[control], "o", ms=2.2, mfc="white", mec=CONTROL_RING, mew=0.5, zorder=5)
    slope, intercept = np.polyfit(v, rate, 1)
    xs = np.linspace(v.min(), v.max(), 48)
    ax.plot(xs, slope * xs + intercept, color=colour, lw=0.55, alpha=0.9, zorder=1.8, ls=(0, (2.2, 1.6)),
            dash_capstyle="butt")
    ax.grid(False, which="both")
    ax.spines[["top", "right"]].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#999")
        ax.spines[side].set_linewidth(0.5)
    ax.set_ylim(bottom - 0.09 * (top - bottom), top + 0.09 * (top - bottom))
    ax.set_xticklabels([])
    ax.set_yticklabels([])
    ax.tick_params(labelsize=5.0, pad=1.0, length=0, color="#999")
    if first:
        ax.set_xlabel("geometry", fontsize=5.6, labelpad=1.5)
        ax.set_ylabel("behavior", fontsize=5.6, labelpad=1.5)
    else:
        for spine in ax.spines.values():
            spine.set_visible(False)
    rho = spearmanr(v, rate)[0]
    ax.text(1.0, 1.0 + 0.020 / INSET, rf"$\rho = {rho:.2f}$", transform=ax.transAxes, fontsize=5.2, color=colour,
            ha="right", va="bottom", zorder=6)
    return rho


def draw_correlations(cv, data):
    spots = [(Q_COL[0], Q_ROW[0]), (Q_COL[1], Q_ROW[0]), (Q_COL[0], Q_ROW[1])]
    rhos = {}
    for (reading, colour), (x, y) in zip(INSETS, spots):
        rhos[reading] = draw_inset(cv.axes(x, y, INSET, INSET), data, reading, colour, (x, y) == spots[0])
    ellipsis(cv, Q_COL[1] + INSET / 2, Q_ROW[1] + INSET / 2, MAUVE, ms=2.35, dx=0.106)   # the empty fourth cell
    return rhos


def main():
    style.use(9)
    names = geometry.cast(FAMILY)
    assistant, default = names.index(geometry.ASSISTANT), names.index(geometry.DEFAULT)
    evil = sorted(names.index(role) for role in geometry.evil_roles(FAMILY))
    clouds = projected_clouds()
    lim = Limits(clouds, assistant)
    rows = table_rows()
    data = inset_data()

    cv = Canvas()
    draw_title(cv)
    draw_table(cv, rows)
    draw_column_heads(cv)
    draw_clouds(cv, rows, clouds, lim, assistant, default, evil)
    draw_fields(cv, rows, clouds, lim, assistant)
    draw_row_ellipses(cv)
    elbow = draw_gathering(cv)
    draw_correlations_frame(cv, *elbow)
    rhos = draw_correlations(cv, data)

    print(f"{FAMILY} at {DEPTH}: cast of {len(names)} roles, {len(evil)} evil roles")
    for name, m, c, _ in rows:
        print(f"  row {name}: M {m}, C {c}")
    print(f"  insets over {len(data)} LoRA fine-tunes: "
          + ", ".join(f"{reading} rho {rho:+.2f}" for reading, rho in rhos.items()))
    style.save(cv.fig, "fig02_pipeline", dpi=300, bbox_inches=Bbox([[0, BOTTOM], [WIDTH, TOP]]))


if __name__ == "__main__":
    main()
