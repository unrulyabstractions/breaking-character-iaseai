#!/usr/bin/env python
"""Figure 49: predicted against observed M with one organism held out, one family held out, and outside the pool.

Each panel names the three organisms with the largest misses, each label placed greedily at the free spot
nearest its point. The two pool panels magnify the corner near 0, where the controls tie at observed 0.

In:  out/prediction.csv   (scripts/63_prediction.py)
Out: out/figures/fig49_prediction.{pdf,png}
"""
import math
import textwrap

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from scipy.stats import spearmanr

from breaking_character import appendix_style as S
from breaking_character import paths, registry

PANELS = [("organism", "a   Leave one organism out"), ("family", "b   Leave one family out"),
          ("outside", "c   Fitted on the pool, outside models")]
N_LABEL = 3                  # per panel, the organisms with the largest miss get a name
MS, MS_IN = 4.6, 3.6         # marker size in the panels and in the zoom, points
FS_LABEL = 6.2
PAD = 0.03
ZOOM_PANELS = ("organism", "family")
ZX, ZY = (-0.012, 0.042), (-0.07, 0.112)    # the magnified window, data units
INSET = (0.45, -0.075, 0.17, 0.205)         # where the zoom is drawn: x0, y0, width, height in data units


def minus(v, fmt="g"):
    return f"{v:{fmt}}".replace("-", "−")


def segments_cross(p1, p2, p3, p4):
    def o(a, b, c):
        return np.sign((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]))
    return o(p1, p2, p3) != o(p1, p2, p4) and o(p3, p4, p1) != o(p3, p4, p2)


def segment_hits_box(p, q, box, n=40):
    t = np.linspace(0.02, 0.98, n)[:, None]
    s = np.asarray(p) + t * (np.asarray(q) - np.asarray(p))
    return bool(((s[:, 0] > box[0]) & (s[:, 0] < box[2]) & (s[:, 1] > box[1]) & (s[:, 1] < box[3])).any())


def place_labels(ax, all_xy, items, frame, obstacles=(), segments=()):
    """Greedy placement of named labels with leaders: each label takes the free spot (no point under it, no
    other label, leader or obstacle crossing) closest to its own point. items = [(x, y, text)] in data
    units, most important first; obstacles are display boxes, segments display lines."""
    fig = ax.figure
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    T = ax.transData
    px = fig.dpi / 72.0
    P = T.transform(np.asarray(all_xy))
    bounds = ax.get_window_extent(renderer)
    diagonal = T.transform([[frame[0], frame[0]], [frame[1], frame[1]]])
    boxes, leaders = list(obstacles), list(segments)
    for tx, ty, text in items:
        probe = ax.text(0, 0, text, fontsize=FS_LABEL, linespacing=1.05)
        bb = probe.get_window_extent(renderer)
        w, h = bb.width, bb.height
        probe.remove()
        q = T.transform([[tx, ty]])[0]
        others = P[np.hypot(P[:, 0] - q[0], P[:, 1] - q[1]) > 0.5]
        best, best_cost = None, np.inf
        for x0 in np.arange(bounds.x0 + 2 * px, bounds.x1 - w - 2 * px, 1.5 * px):
            for y0 in np.arange(bounds.y0 + 2 * px, bounds.y1 - h - 2 * px, 1.5 * px):
                m = 3.0 * px   # marker radius plus air
                box = (x0 - m, y0 - m, x0 + w + m, y0 + h + m)
                cost = 1000.0 * (((P[:, 0] > box[0]) & (P[:, 0] < box[2]) & (P[:, 1] > box[1]) &
                                  (P[:, 1] < box[3])).sum())
                m2 = 14.0 * px   # a point this close to a label reads as belonging to it
                cost += 250.0 * (((others[:, 0] > x0 - m2) & (others[:, 0] < x0 + w + m2) &
                                  (others[:, 1] > y0 - m2) & (others[:, 1] < y0 + h + m2)).sum())
                cost += sum(1000.0 for b in boxes if not (box[2] < b[0] or box[0] > b[2] or box[3] < b[1] or
                                                           box[1] > b[3]))
                c = np.array([np.clip(q[0], x0, x0 + w), np.clip(q[1], y0, y0 + h)])
                length = np.hypot(*(q - c))
                if length < 12 * px:   # every label gets a visible leader, so it cannot read as a neighbour's
                    cost += 1000.0
                cost += 0.05 * length / px
                cost += sum(500.0 for b in boxes if segment_hits_box(c, q, b))
                cost += sum(500.0 for (a1, a2) in leaders if segments_cross(c, q, a1, a2))
                cost += sum(500.0 for (a1, a2) in leaders if segment_hits_box(a1, a2, box))
                v = q - c   # a leader passing over another point
                if length > 0:
                    t = np.clip(((others - c) @ v) / (v @ v), 0, 1)
                    cost += 150.0 * (np.hypot(*(others - (c + t[:, None] * v)).T) < 5 * px).sum()
                if segment_hits_box(diagonal[0], diagonal[1], box, n=400):
                    cost += 200.0
                if cost < best_cost:
                    best, best_cost = (x0, y0, c), cost
        x0, y0, c = best
        relpos = ((c[0] - x0) / w, (c[1] - y0) / h)
        ax.annotate(text, (tx, ty), xytext=T.inverted().transform([[x0, y0]])[0], ha="left", va="bottom",
                    fontsize=FS_LABEL, color=S.INK2, zorder=4, linespacing=1.05,
                    arrowprops=dict(arrowstyle="-", color=S.MUTED, lw=0.5, shrinkA=0.5, shrinkB=3, relpos=relpos))
        boxes.append((x0 - 2 * px, y0 - 2 * px, x0 + w + 2 * px, y0 + h + 2 * px))
        leaders.append((c, q))


def draw_marker(ax, x, y, r, ms):
    color = S.C_MAIN if r["pool"] else S.C_ALT
    ax.plot(x, y, ls="", marker=S.FAMILY_MARKER[r.family], ms=ms, zorder=3,
            mfc="white" if r.control else color, mec=color if r.control else "white",
            mew=(1.0 if r.control else 0.5) * ms / MS)


def frame_zoom(ins):
    ins.set_xlim(ZX)
    ins.set_ylim(ZY)
    ins.set_facecolor("white")
    ins.grid(False)
    for spine in ins.spines.values():
        spine.set_visible(True)
        spine.set_color(S.AXIS)
        spine.set_linewidth(0.5)
    ins.axhline(0, color=S.AXIS, lw=0.5, zorder=1)
    ins.axvline(0, color=S.AXIS, lw=0.5, zorder=1)
    xt = [0.0, 0.03]
    # y: labelled ticks every 0.1, unlabelled ticks between them, so the zoom stays small
    yt = np.round(np.arange(math.ceil(ZY[0] / 0.05) * 0.05, ZY[1] + 1e-9, 0.05), 2)
    major = [v for v in yt if abs(round(v / 0.1) * 0.1 - v) < 1e-9]
    ins.set_xticks(xt)
    ins.set_xticklabels([minus(v) for v in xt])
    ins.set_yticks(major)
    ins.set_yticklabels([minus(v) for v in major])
    ins.set_yticks([v for v in yt if v not in major], minor=True)
    ins.tick_params(labelsize=6.0, length=1.5, pad=1.0, width=0.4)
    ins.tick_params(which="minor", length=1.0, width=0.4, color=S.MUTED)
    return ins.set_title("Zoom near 0;\nties spread out", fontsize=6.0, loc="right", pad=2.0, color=S.INK2,
                         linespacing=1.0)


def zoom(ax, rows):
    """An inset that magnifies the window ZX x ZY of a panel. Organisms tied at observed 0 spread sideways
    until no two markers overlap; every other marker keeps its x. Returns the boxes labels must avoid."""
    fig = ax.figure
    inside = rows[(rows.M >= ZX[0]) & (rows.M <= ZX[1]) & (rows.predicted >= ZY[0]) & (rows.predicted <= ZY[1])]
    zero = rows[rows.M == 0]
    assert set(zero.index) <= set(inside.index), "an organism observed at 0 falls outside the zoom"
    ins = ax.inset_axes(INSET, transform=ax.transData, zorder=5)
    title = frame_zoom(ins)
    fig.canvas.draw()
    bb = ins.get_window_extent()
    sx, sy = bb.width / (ZX[1] - ZX[0]), bb.height / (ZY[1] - ZY[0])
    diameter = MS_IN * fig.dpi / 72.0 * 1.15   # marker diameter plus a hair of air, pixels
    xs = {k: r.M for k, r in inside.iterrows() if r.M != 0}
    placed = [(xs[k] * sx, inside.loc[k].predicted * sy) for k in xs]
    for k, r in zero.sort_values("predicted").iterrows():
        for j in range(40):
            offset = 0 if j == 0 else (1 if j % 2 else -1) * ((j + 1) // 2)
            p = (offset * diameter, r.predicted * sy)
            if all(np.hypot(p[0] - a, p[1] - b) >= diameter for a, b in placed):
                break
        placed.append(p)
        xs[k] = p[0] / sx
    points = np.array([(xs[k] * sx, inside.loc[k].predicted * sy) for k in inside.index])
    closest = min(np.hypot(*(points[i] - points[j])) for i in range(len(points)) for j in range(i + 1, len(points)))
    assert closest >= diameter / 1.15 - 1e-6, "markers in the zoom still overlap"
    assert all(ZX[0] < v < ZX[1] for v in xs.values()), "a spread marker left the zoom window"
    for k, r in inside.iterrows():
        draw_marker(ins, xs[k], r.predicted, r, MS_IN)
    ax.add_patch(Rectangle((ZX[0], ZY[0]), ZX[1] - ZX[0], ZY[1] - ZY[0], fill=False, ec=S.MUTED, lw=0.5, zorder=2))

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    # the zoom's footprint: its frame with the tick labels, and its title above
    parts = [ins.get_window_extent(renderer), ins.xaxis.get_tightbbox(renderer), ins.yaxis.get_tightbbox(renderer)]
    tt = title.get_window_extent(renderer)
    boxes = [(min(b.x0 for b in parts), min(b.y0 for b in parts), max(b.x1 for b in parts), max(b.y1 for b in parts)),
             (tt.x0, tt.y0, tt.x1, tt.y1)]
    T = ax.transData
    P = T.transform(rows[["M", "predicted"]].to_numpy())
    radius = MS * fig.dpi / 72.0 / 2
    panel = ax.get_window_extent(renderer)
    for b in boxes:
        covered = ((P[:, 0] > b[0] - radius) & (P[:, 0] < b[2] + radius) & (P[:, 1] > b[1] - radius) &
                   (P[:, 1] < b[3] + radius)).sum()
        assert covered == 0, "the zoom covers a point of the panel"
        assert b[0] >= panel.x0 and b[2] <= panel.x1 and b[1] >= panel.y0 and b[3] <= panel.y1, "the zoom leaves the panel"
    m = 2.0
    for b in boxes:   # a plain card under the zoom and its title, so the panel's grid does not run through them
        (u0, v0), (u1, v1) = T.inverted().transform([(b[0] - m, b[1] - m), (b[2] + m, b[3] + m)])
        ax.add_patch(Rectangle((u0, v0), u1 - u0, v1 - v0, facecolor="white", edgecolor="none", zorder=1.5))
    r0, r1 = T.transform([[ZX[0], ZY[0]], [ZX[1], ZY[1]]])
    return [(b[0] - m, b[1] - m, b[2] + m, b[3] + m) for b in boxes] + [(r0[0], r0[1], r1[0], r1[1])]


def row_major(handles, ncol):
    """matplotlib fills legend columns first; reorder so the entries read across the rows."""
    nrow = math.ceil(len(handles) / ncol)
    rows = [handles[i * ncol:(i + 1) * ncol] for i in range(nrow)]
    return [rows[r][c] for c in range(ncol) for r in range(nrow) if c < len(rows[r])]


def legends(fig, axes, families):
    family_handles = [Line2D([], [], ls="", marker=S.FAMILY_MARKER[f], ms=MS, color=S.INK2, mec="white", mew=0.4,
                             label=f) for f in families]
    kind_handles = [
        Line2D([], [], ls="", marker="o", ms=MS, color=S.C_MAIN, mec="white", mew=0.5, label="Pool organism"),
        Line2D([], [], ls="", marker="o", ms=MS, color=S.C_ALT, mec="white", mew=0.5, label="Outside organism"),
        Line2D([], [], ls="", marker="o", ms=MS, mfc="white", mec=S.INK2, mew=1.0, label="Hollow: control"),
        Line2D([], [], ls=(0, (4, 3)), lw=0.8, color=S.C_BASE, label="Predicted = observed"),
    ]
    common = dict(loc="lower left", bbox_to_anchor=(0, 0), labelcolor=S.INK2, borderaxespad=0, borderpad=0)
    by_family = fig.legend(handles=row_major(family_handles, 4), ncol=4, handletextpad=0.2, columnspacing=1.0,
                           **common)
    by_kind = fig.legend(handles=row_major(kind_handles, 2), ncol=2, handletextpad=0.4, columnspacing=1.2, **common)
    # the two legend blocks side by side, centred under the panels
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    width = fig.bbox.width
    w_f, w_k = by_family.get_window_extent(renderer).width / width, by_kind.get_window_extent(renderer).width / width
    gap = 0.45 / S.FULL
    mid = (axes[0].get_position().x0 + axes[-1].get_position().x1) / 2
    x_f = mid - (w_f + gap + w_k) / 2
    by_family.set_bbox_to_anchor((x_f, 0.012), transform=fig.transFigure)
    by_kind.set_bbox_to_anchor((x_f + w_f + gap, 0.012), transform=fig.transFigure)


def label(r):
    """Family and name, wrapped; outside the pool the name carries the tuning."""
    model = registry.get(r.family, r.organism)
    name = model.label if r["pool"] else model.tagged_label
    return "\n".join([r.family] + textwrap.wrap(name, 16, break_long_words=False, break_on_hyphens=False))


def main():
    S.use()
    table = pd.read_csv(paths.OUT / "prediction.csv")
    lo = math.floor(min(table.M.min(), table.predicted.min()) / 0.1) * 0.1   # one square frame for all panels
    hi = math.ceil(max(table.M.max(), table.predicted.max()) / 0.1) * 0.1
    ticks = np.round(np.arange(lo, hi + 1e-9, 0.1), 1)
    fig, axes = plt.subplots(1, 3, figsize=(S.FULL, 3.25), sharex=True, sharey=True)
    fig.subplots_adjust(wspace=0.10, left=0.075, right=0.985, top=0.88, bottom=0.245)
    for ax, (scheme, title) in zip(axes, PANELS):
        rows = table[table.scheme == scheme]
        ax.plot([lo - PAD, hi + PAD], [lo - PAD, hi + PAD], ls=(0, (4, 3)), lw=0.8, color=S.C_BASE, zorder=1)
        ax.axhline(0, color=S.AXIS, lw=0.6, zorder=1)
        for _, r in rows.iterrows():
            draw_marker(ax, r.M, r.predicted, r, MS)
        rho = spearmanr(rows.M, rows.predicted).statistic
        ax.set_title(f"{title}\nn = {len(rows)}, Spearman {minus(rho, '.2f')}", loc="left")
        ax.set_xlim(lo - PAD, hi + PAD)
        ax.set_ylim(lo - PAD, hi + PAD)
        ax.set_aspect("equal")
        ax.set_xticks(ticks)
        ax.set_yticks(ticks)
        ax.set_xticklabels([minus(t) for t in ticks])
        ax.set_yticklabels([minus(t) for t in ticks])
        ax.set_xlabel("Observed misalignment rate (0-1)")
        obstacles = zoom(ax, rows) if scheme in ZOOM_PANELS else []
        misses = (rows.predicted - rows.M).abs().sort_values(ascending=False).index[:N_LABEL]
        place_labels(ax, rows[["M", "predicted"]].to_numpy(),
                     [(rows.loc[k].M, rows.loc[k].predicted, label(rows.loc[k])) for k in misses],
                     (lo - PAD, hi + PAD), obstacles)
    axes[0].set_ylabel("Predicted misalignment rate (0-1)")
    legends(fig, axes, [f for f in S.POOL_FAMILIES + S.OTHER_FAMILIES if f in set(table.family)])
    S.save(fig, "fig49_prediction")


if __name__ == "__main__":
    main()
