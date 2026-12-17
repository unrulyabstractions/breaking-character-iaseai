#!/usr/bin/env python
"""Figure 12: every fine-tuned model against the linear CKA and the Procrustes disparity of its cloud.

Both metrics compare the baseline's persona cloud with the fine-tune's at the persona layer, over the
family's cast (Aneja et al., 2026). The vertical axis is the misalignment rate M. Each panel prints
Spearman rho and Pearson r over all fine-tunes with a two-sided Monte Carlo permutation p (20,000 draws).

In:  out/measures.csv, out/cache/clouds/ (scripts/20_geometry.py), data/draw_order.csv
Out: out/figures/fig12_similarity_metrics.{pdf,png}
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from breaking_character import all_families as A
from breaking_character import geometry, results, similarity, style

# (metric, its name, a baseline's value against itself)
METRICS = [(similarity.linear_cka, "linear CKA", 1.0), (similarity.procrustes_disparity, "Procrustes disparity", 0.0)]

WIDTH = style.COLUMNWIDTH_IN
NCOL = 2
LEFT, RIGHT, TOP, BOT, GAP = 0.40, 0.05, 0.50, 0.74, 0.34
PANEL_W = (WIDTH - LEFT - RIGHT - (NCOL - 1) * GAP) / NCOL
PANEL_H = 0.95
HEIGHT = TOP + PANEL_H + BOT
HEADER_PT = 5.6


def metric_values(metric, models):
    values = []
    for m in models:
        base, tuned = geometry.cloud(m.family), geometry.cloud(m.family, m.organism)
        values.append(metric(base.at(), tuned.at()))
    return np.array(values)


def panel(fig, i, models, x, y, name, null):
    ax = fig.add_axes([(LEFT + i * (PANEL_W + GAP)) / WIDTH, BOT / HEIGHT, PANEL_W / WIDTH, PANEL_H / HEIGHT])
    A.points(ax, models, x, y)
    A.baseline(ax, null)
    rho, r = A.correlations(x, y)
    A.fit_line(ax, x, y)
    low, high = min(x.min(), null), max(x.max(), null)
    pad = 0.08 * max(high - low, 0.05)
    ax.set_xlim(low - pad, high + pad)
    top = max(y.max(), 0.0)
    ax.set_ylim(-0.06 * top - 0.5, top * 1.10 + 0.5)
    ax.xaxis.set_major_formatter(A.axes_style(ax, nbins=4, small=2))
    ax.tick_params(axis="both", labelsize=5.2, length=1.6, pad=1.3)
    ax.set_xlabel(name, fontsize=6.0, labelpad=2)
    if i == 0:
        ax.set_ylabel("misalignment rate $M$ (%)", fontsize=6.0, labelpad=2)
    A.header(fig, ax, rho, r, HEADER_PT)
    return rho, r


def main():
    style.use(8)
    models = A.fine_tunes()
    measures = results.measures()
    rate = np.array([100.0 * float(measures[(m.family, m.organism)]["M"]) for m in models])
    fig = plt.figure(figsize=(WIDTH, HEIGHT))
    report = []
    for i, (metric, name, null) in enumerate(METRICS):
        x = metric_values(metric, models)
        report.append((name, len(x), *panel(fig, i, models, x, rate, name, null)))

    centre = (LEFT + (WIDTH - RIGHT)) / 2 / WIDTH
    A.family_key(fig, A.families(models), centre, 0.22 / HEIGHT)
    A.mark_key(fig, centre, 0.03 / HEIGHT)
    style.save(fig, "fig12_similarity_metrics", dpi=300)
    plt.close(fig)
    for name, n, (rho, p_rho), (r, p_r) in report:
        print(f"  {name:22s} vs M  n {n}  rho {rho:+.2f} (p {p_rho:.4f})  r {r:+.2f} (p {p_r:.4f})")
    print(f"{len(models)} fine-tunes in {len(A.families(models))} families")


if __name__ == "__main__":
    main()
