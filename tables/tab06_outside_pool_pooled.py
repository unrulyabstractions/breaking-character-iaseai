#!/usr/bin/env python
"""Table 6: the six readings outside the pool, pooled over four blocks, against M, B and C.

In:  out/measures.csv                         (scripts/10_behavior.py)
     out/readings.csv                         (scripts/20_geometry.py)
     <hub>/<family>/<organism>/vectors/*.pt   the clouds, for the per-role readings
Out: out/tables/tab06_outside_pool_pooled.tex

The blocks are Mistral-24B, Gemma-3-12B, Llama-3.1-8B and the full fine-tunes of Qwen2.5-14B. For each
measure, "best" is the block Spearman furthest in the pool's direction, rho-bar the mean of the four,
and p the exact two-sided permutation p of rho-bar with the measure shuffled inside each block. The
coherence falls as misalignment rises, so its direction is the pool's reversed. Each measure's
smallest p is bold.
"""
import numpy as np

from breaking_character import blocks, stats, tables

BLOCKS = ["Mistral-24B", "Gemma-3-12B", "Llama-3.1-8B", "Qwen2.5-14B (full)"]
MEASURES = {"M": 1, "B": 1, "C": -1}     # each measure's direction against misalignment
NAMES = {"assistant_shift_deviation": "shift deviation", "assistant_evil_slip": "evil slip",
         "orientation_distortion": "orientation distortion", "radial_distortion": "radial distortion",
         "axial_contraction": "axial contraction", "knn_retention": "kNN retention"}
HEADER = [r"\begin{tabular}{@{}l rrr rrr rrr@{}}", r"\toprule",
          r" & \multicolumn{3}{c}{$M$} & \multicolumn{3}{c}{$B$} & \multicolumn{3}{c}{$C$} \\",
          r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-10}",
          r"reading & best & $\bar\rho$ & $p$ & best & $\bar\rho$ & $p$ & best & $\bar\rho$ & $p$ \\", r"\midrule"]


def signed(q):
    return f"{q:+.2f}".replace("0.", ".").replace("-", "$-$").replace("+", "$+$")


def cells(reading, measure):
    """(best, rho-bar, p) of one reading against one measure over the four blocks."""
    xs, ys = [], []
    for name in BLOCKS:
        pts = [blocks.point(m, reading, measure) for m in blocks.outside_block(name).models if m.rated]
        xs.append([p.x for p in pts])
        ys.append([p.y for p in pts])
    rhos = [stats.spearman(x, y) for x, y in zip(xs, ys)]
    direction = blocks.POOL_TREND[reading] * MEASURES[measure]
    best = max(rhos, key=lambda q: direction * q) if direction else None
    return best, float(np.mean(rhos)), stats.pooled_exact_p(xs, ys)


def main():
    readings = list(blocks.POOL_TREND)
    grid = {(r, m): cells(r, m) for r in readings for m in MEASURES}
    bold = {m: min(readings, key=lambda r: grid[(r, m)][2]) for m in MEASURES}
    lines = list(HEADER)
    for r in readings:
        row = [NAMES[r]]
        for m in MEASURES:
            best, rho_bar, p = grid[(r, m)]
            texts = ["--" if best is None else signed(best), signed(rho_bar), f"{p:.3f}".lstrip("0")]
            row += [rf"\textbf{{{t}}}" for t in texts] if bold[m] == r else texts
        lines.append(" & ".join(row) + r" \\")
    tables.write("tab06_outside_pool_pooled.tex", lines + [r"\bottomrule", r"\end{tabular}"])


if __name__ == "__main__":
    main()
