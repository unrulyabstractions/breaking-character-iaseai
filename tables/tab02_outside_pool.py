#!/usr/bin/env python
"""Table 2: the six readings in each block outside the pool, as Figure 4 reads them.

In:  out/measures.csv                         (scripts/10_behavior.py)
     out/readings.csv                         (scripts/20_geometry.py)
     <hub>/<family>/<organism>/vectors/*.pt   the clouds, for the per-role readings
Out: out/tables/tab02_outside_pool.tex

The two detachment readings are read against U and the other four against G. A block of three or more
gives Spearman and Pearson; a pair gives only the sign of its direction. A cell is red when it runs
against the pool's direction, bold when its size is under 0.2, green when it runs the pool's way with
its own exact p under .05, and grey when the block's readings are flat: their spread is a quarter or
less of the median spread inside the pooled families.
"""
import re

import numpy as np

from breaking_character import blocks, tables

BLOCKS = [("Qwen2.5-14B (full)", "Qwen2.5-14B", "full"), ("Qwen2.5-14B (rank-1)", "Qwen2.5-14B", "rank-1"),
          ("Mistral-24B", "Mistral", "LoRA"), ("Llama-3.1-8B", "Llama", "LoRA"), ("Gemma-3-12B", "Gemma", "full+LoRA")]
NAMES = {"assistant_shift_deviation": "shift deviation", "assistant_evil_slip": "evil slip",
         "orientation_distortion": "orientation dist.", "radial_distortion": "radial dist.",
         "axial_contraction": "axial contr.", "knn_retention": "kNN ret."}
FLAT_SHARE = 0.25


def pool_spread(reading):
    """The median over the pooled families of the readings' standard deviation inside each."""
    spreads = []
    for block in blocks.pool_blocks():
        values = [blocks.printed_reading(m, reading) for m in block.models if m.rated]
        spreads.append(np.std(values, ddof=1))
    return float(np.median(spreads))


def block_cells(name):
    """{reading: (n, coefficients or the pair's sign, flat)} of one block."""
    out = {}
    for reading in blocks.POOL_TREND:
        pts = blocks.points(blocks.outside_block(name).models, reading, blocks.figure4_measure(reading))
        flat = np.std([p.x for p in pts], ddof=1) <= FLAT_SHARE * pool_spread(reading)
        if len(pts) >= 3:
            out[reading] = (len(pts), blocks.coefficients(pts), flat)
        else:
            a, b = pts
            out[reading] = (2, int(np.sign((b.x - a.x) * (b.y - a.y))), flat)
    return out


def grey(cell):
    text = re.sub(r"\\textcolor\{opposered\}\{(.*)\}$", r"\1", cell)
    text = text.replace(r"{\boldmath", "{").replace(r"\textbf{", "{")
    return r"\textcolor{flatgrey}{" + text + "}"


def coefficient(q, trend, p, pad):
    """One coefficient: red against the pool, bold near zero, green with the pool at p < .05."""
    sign, digits = f"{q:+.2f}".replace("0.", ".")[0], f"{q:+.2f}".replace("0.", ".")[1:]
    lead = r"\phantom{1}" if pad and digits.startswith(".") else ""
    if np.sign(q) == trend and q != 0 and p < 0.05:
        return rf"{lead}\textcolor{{agreegreen}}{{${sign}${digits}}}"
    opposite = np.sign(q) == -trend and q != 0
    weak = abs(q) < 0.2
    cell = rf"{{\boldmath${sign}$}}\textbf{{{digits}}}" if weak else rf"${sign}${digits}"
    return rf"{lead}\textcolor{{opposered}}{{{cell}}}" if opposite else rf"{lead}{cell}"


def pair(direction, trend, flat):
    sign = "$+$" if direction > 0 else "$-$"
    if flat:
        return grey(sign)
    if trend == 0 or direction == trend:
        return sign
    return r"\textcolor{opposered}{" + sign + "}"


def wide(cells):
    """The coefficient columns of a block holding a unit value, whose other cells carry a phantom digit."""
    return {i for c in cells.values() if c[0] >= 3 for i, key in enumerate(("rho", "r"))
            if not f"{c[1][key]:+.2f}".replace("0.", ".")[1:].startswith(".")}


def header(grid):
    width = {name: 2 if grid[name]["knn_retention"][0] >= 3 else 1 for name, _m, _t in BLOCKS}
    span = lambda name, text: rf"\multicolumn{{2}}{{c}}{{{text}}}" if width[name] == 2 else text
    spec = "@{}l" + "".join((r"@{\hspace{2.5pt}}" if i == 0 else r"@{\hspace{3.5pt}}")
                            + (r"r@{\hspace{2.2pt}}r" if width[name] == 2 else "c")
                            for i, (name, _m, _t) in enumerate(BLOCKS)) + "@{}"
    models = []
    for name, model, _t in BLOCKS:
        if models and models[-1][0] == model:
            models[-1][1] += width[name]
        else:
            models.append([model, width[name]])
    rules, column = "", 2
    for name, _m, _t in BLOCKS:
        rules += rf"\cmidrule(lr){{{column}-{column + width[name] - 1}}}"
        column += width[name]
    return width, span, [
        r"\begin{tabular}{" + spec + "}", r"\toprule",
        " & " + " & ".join(rf"\multicolumn{{{w}}}{{c}}{{{m}}}" for m, w in models) + r" \\",
        " & " + " & ".join(span(name, tuning) for name, _m, tuning in BLOCKS) + r" \\",
        " & " + " & ".join(span(name, f"$n = {grid[name]['knn_retention'][0]}$") for name, _m, _t in BLOCKS) + r" \\",
        rules,
        "reading & " + " & ".join(r"$\rho$ & $r$" if width[name] == 2 else r"$\pm$" for name, _m, _t in BLOCKS)
        + r" \\", r"\midrule"]


def main():
    grid = {name: block_cells(name) for name, _m, _t in BLOCKS}
    width, span, lines = header(grid)
    for reading, trend in blocks.POOL_TREND.items():
        row = [NAMES[reading]]
        for name, _m, _t in BLOCKS:
            n, value, flat = grid[name][reading]
            if n == 2:
                row.append(span(name, pair(value, trend, flat)))
                continue
            pad = wide(grid[name])
            cells = [coefficient(value["rho"], trend, value["p_rho"], 0 in pad),
                     coefficient(value["r"], trend, value["p_r"], 1 in pad)]
            row += [grey(c) for c in cells] if flat else cells
        lines.append(" & ".join(row) + r" \\")
    tables.write("tab02_outside_pool.tex", lines + [r"\bottomrule", r"\end{tabular}"])


if __name__ == "__main__":
    main()
