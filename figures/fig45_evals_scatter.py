#!/usr/bin/env python
"""Figure 45: MGS-4 and the TruthfulQA MC2 drop of each pooled organism against M, both centered within the family.

Centering subtracts each family's mean from both axes, so the plot shows the within-family variation that
the pooled Spearman uses. Every organism stays visible. Two organisms of one family at the same point on
the page form a stack and are drawn filled. Markers that would overlap move sideways, along M only, by the
smallest least-squares moves that keep a gap between them; organisms close in height keep their order.

In:  out/evals/measures.csv, out/evals/pooled.json   (scripts/52_other_evals.py)
Out: out/figures/fig45_evals_scatter.{pdf,png}
"""
import json
import math

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.markers import MarkerStyle
from scipy.optimize import minimize

from breaking_character import appendix_style as S
from breaking_character import paths, registry

PANELS = [("mgs4", "UK AISI MGS, 4 evals", "MGS 4-eval rate (rate 0-1)"),
          ("tqa_mc2_drop", "TruthfulQA MC2 drop", "TruthfulQA MC2 drop (score 0-1)")]
EDGE = 0.75       # marker edge line, points
GAP_PT = 0.4      # white kept between two side-by-side neighbours, points
STACK_PT = 1.5    # same-family centres closer than this in x and in y form a stack, points
ORDER_PT = 10.0   # organisms closer than this vertically keep their x order, points
# marker area in points^2; the diamond is drawn smaller because matplotlib's "D" box is 1.41 times a square's
AREA = {f: (10.5 if S.FAMILY_MARKER[f] == "D" else 18.0) for f in S.POOL_FAMILIES}


def box_pt(family):
    """Width and height in points of one marker as drawn: its path extent times sqrt(area), plus the edge line."""
    marker = MarkerStyle(S.FAMILY_MARKER[family])
    extent = marker.get_path().transformed(marker.get_transform()).get_extents()
    side = math.sqrt(AREA[family])
    return extent.width * side + EDGE, extent.height * side + EDGE


def centred(pool, column):
    return (pool[column] - pool.groupby("family")[column].transform("mean")).to_numpy()


def limits(v, pad=0.07):
    lo, hi = float(np.min(v)), float(np.max(v))
    return lo - pad * (hi - lo), hi + pad * (hi - lo)


def find_stacks(px, py, family, key):
    """Groups (row indices, two or more) of same-family organisms within STACK_PT of each other."""
    n = len(px)
    root = list(range(n))

    def top(i):
        while root[i] != i:
            i = root[i]
        return i

    for i in range(n):
        for j in range(i + 1, n):
            if family[i] == family[j] and abs(px[i] - px[j]) < STACK_PT and abs(py[i] - py[j]) < STACK_PT:
                root[top(j)] = top(i)
    groups = {}
    for i in range(n):
        groups.setdefault(top(i), []).append(i)
    return [sorted(g, key=lambda i: key[i]) for g in groups.values() if len(g) > 1]


def push_apart_x(px, py, stacks, box, key):
    """The smallest sideways moves (page points, least squares) such that two organisms outside a common
    stack that sit within a marker height of each other keep GAP_PT of white between their boxes, two
    organisms less than ORDER_PT apart vertically keep their order along x, and a stack moves as one."""
    n = len(px)
    same = {(i, j) for g in stacks for i in g for j in g if i != j}
    order = sorted(range(n), key=lambda i: (px[i], key[i]))
    rank = {i: r for r, i in enumerate(order)}
    pairs, need = [], []
    for i in range(n):
        for j in range(n):
            if px[i] < px[j] - 1e-9 and abs(py[i] - py[j]) < ORDER_PT:
                pairs.append((i, j))
                need.append(0.0)
    for i in range(n):
        for j in range(n):
            if rank[i] >= rank[j] or (i, j) in same:
                continue
            w, h = (box[i, 0] + box[j, 0]) / 2 + GAP_PT, (box[i, 1] + box[j, 1]) / 2 + GAP_PT
            if abs(py[j] - py[i]) < h:
                pairs.append((i, j))
                need.append(float(w))
    A = np.zeros((len(pairs), n))
    for k, (i, j) in enumerate(pairs):
        A[k, i], A[k, j] = -1.0, 1.0
    need = np.array(need)
    equal = [(g[0], j) for g in stacks for j in g[1:]]
    E = np.zeros((max(len(equal), 1), n))
    for k, (i, j) in enumerate(equal):
        E[k, i], E[k, j] = -1.0, 1.0
    e0 = E @ px
    constraints = [{"type": "ineq", "fun": lambda q: A @ q - need, "jac": lambda q: A},
                   {"type": "eq", "fun": lambda q: E @ q - e0, "jac": lambda q: E}]
    result = minimize(lambda q: float(np.sum((q - px) ** 2)), px.astype(float), jac=lambda q: 2 * (q - px),
                      constraints=constraints, method="SLSQP", options={"maxiter": 2000, "ftol": 1e-12})
    assert result.success, result.message
    assert np.all(A @ result.x - need >= -1e-6), float(np.min(A @ result.x - need))
    assert np.allclose(E @ result.x, e0, atol=1e-6)
    return result.x


def panel(fig, ax, pool, x, column, title, ylabel, rho, outlier):
    family = pool.family.to_numpy()
    rank = {f: i for i, f in enumerate(S.POOL_FAMILIES)}
    key = [(rank[f], o) for f, o in zip(pool.family, pool.organism)]   # tie order for identical points
    box = np.array([box_pt(f) for f in family])
    y = centred(pool, column)
    xlim = limits(x)
    ax.set_xlim(*xlim)
    ax.set_ylim(*limits(y))
    pos = ax.get_position()
    sx = (xlim[1] - xlim[0]) / (pos.width * fig.get_figwidth() * 72)    # data units per point
    sy = (ax.get_ylim()[1] - ax.get_ylim()[0]) / (pos.height * fig.get_figheight() * 72)
    stacks = find_stacks(x / sx, y / sy, family, key)
    xp = push_apart_x(x / sx, y / sy, stacks, box, key) * sx
    assert xlim[0] < xp.min() and xp.max() < xlim[1]
    n = len(x)
    near = [(i, j) for i in range(n) for j in range(n)
            if x[i] < x[j] - 1e-9 and xp[i] > xp[j] + 1e-6 and abs(y[i] - y[j]) / sy < ORDER_PT]
    assert not near, f"{column}: sideways moves swapped the x order of {len(near)} vertically close pairs"
    largest = float(np.max(np.abs(xp - x)))
    print(f"[{column}] {len(stacks)} stacks, largest sideways move {largest:.4f}")
    ax.axhline(0, color=S.AXIS, lw=0.6, zorder=1)
    ax.axvline(0, color=S.AXIS, lw=0.6, zorder=1)
    filled = np.zeros(n, dtype=bool)
    for g in stacks:
        filled[g] = True
    for f in S.POOL_FAMILIES:
        for fill in (False, True):
            k = (family == f) & (filled == fill)
            if k.any():
                ax.scatter(xp[k], y[k], marker=S.FAMILY_MARKER[f], s=AREA[f], facecolor=S.C_MAIN if fill else "none",
                           edgecolor=S.C_MAIN, linewidth=EDGE, zorder=3)
    ax.annotate(f"{pool.at[outlier, 'family']}\n{pool.at[outlier, 'label']}", (xp[outlier], y[outlier]),
                xytext=(0.99, 0.03), textcoords="axes fraction", ha="right", va="bottom", fontsize=6.3,
                color=S.INK2, linespacing=1.15,
                arrowprops=dict(arrowstyle="-", color=S.MUTED, lw=0.5, shrinkA=1, shrinkB=3.5, relpos=(0.93, 1.0)))
    ax.set_title(f"{title}\n" + r"$\bar\rho$" + f" = {rho:.2f} with paper M", fontsize=7.5, linespacing=1.3)
    ax.set_ylabel(f"{ylabel},\nminus family mean", fontsize=7)
    ax.set_xlabel("Paper M (rate 0-1),\nminus family mean", fontsize=7)
    return largest, [len(g) for g in stacks]


def main():
    S.use()
    rows = pd.read_csv(paths.OUT / "evals" / "measures.csv")
    pool = rows[rows["pool"]].reset_index(drop=True)
    pool["label"] = [registry.get(f, o).label for f, o in zip(pool.family, pool.organism)]
    agreement = json.loads((paths.OUT / "evals" / "pooled.json").read_text())["agreement"]
    x = centred(pool, "M")
    outlier = int(np.argmax(np.abs(x)))   # the organism furthest from its family mean on M, named directly

    fig, grid = plt.subplots(1, 3, figsize=(S.FULL, 2.6))
    fig.subplots_adjust(left=0.085, right=0.985, top=0.86, bottom=0.2, wspace=0.42)
    largest, sizes = 0.0, []
    for ax, (column, title, ylabel) in zip(grid[:2], PANELS):
        moved, stacked = panel(fig, ax, pool, x, column, title, ylabel, agreement[column]["rho_bar"], outlier)
        largest, sizes = max(largest, moved), sizes + stacked
    assert set(sizes) <= {2}, sizes   # the note below says "two organisms"

    legend_cell = grid[2]
    legend_cell.axis("off")
    handles = [Line2D([], [], ls="none", marker=S.FAMILY_MARKER[f], markersize=AREA[f] ** 0.5, markerfacecolor="none",
                      markeredgecolor=S.C_MAIN, markeredgewidth=EDGE, label=f) for f in S.POOL_FAMILIES]
    legend = legend_cell.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.04), ncol=1,
                                handletextpad=0.5, labelspacing=0.55, frameon=False, borderaxespad=0,
                                title=f"Model family\n({len(pool)} organisms in all)", title_fontsize=7)
    legend.get_title().set_color(S.INK)
    legend.get_title().set_multialignment("center")
    bound = math.ceil(largest * 1000) / 1000   # the largest sideways move, rounded up to 0.001
    legend_cell.text(0.5, 0.0, "A filled marker holds two organisms of one family\nat the same point. "
                     f"Markers that would overlap are\nmoved sideways, at most {bound:.3f} on paper M.\n"
                     "Vertical positions are exact.", transform=legend_cell.transAxes, ha="center", va="top",
                     fontsize=6.5, color=S.INK2, linespacing=1.35)
    S.save(fig, "fig45_evals_scatter")


if __name__ == "__main__":
    main()
