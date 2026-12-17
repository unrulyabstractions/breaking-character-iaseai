#!/usr/bin/env python
"""Stage 30, pooled tests: each reading against each measure, pooled within the Qwen LoRA families.

For every reading, measure and depth, the statistic is the mean within-family Spearman over the 34
pool fine-tunes, with the mean within-family Pearson beside it and a two-sided permutation p that
shuffles the measure inside each family. At the persona layer the twelve cells of the six readings
against U and G are also Holm-adjusted.

In:  out/measures.csv, out/readings.csv
     data/draw_order.csv   the row order of the Monte Carlo draws
Out: out/pooled_stats.json, and a table on stdout
Feeds: the pooled correlation of Section 5.3. tests/test_pooled.py compares every cell with
       data/reference/pooled_stats.json.
"""
import csv
import json

from breaking_character import geometry, paths, registry, stats

MEASURES = ["M", "B", "C", "U", "G"]
HEADLINE = ["G", "U"]        # the measures the Holm family covers, at the persona layer


def rows(name):
    with open(paths.OUT / name, newline="") as fh:
        return list(csv.DictReader(fh))


def pool_order():
    """The pool's fine-tunes by family, in the row order the paper's Monte Carlo draws were made in.

    A Monte Carlo draw pairs a shuffle with the rows in their order, so the order fixes p.
    """
    by_family = {}
    order = stats.draw_order("pooled")
    assert sorted(order) == sorted((m.family, m.organism) for m in registry.pool())
    for family, organism in order:
        by_family.setdefault(family, []).append(organism)
    return by_family


def cell(measures, readings, order, reading, measure, depth):
    xs = {f: [float(readings[(f, o, depth)][reading]) for o in organisms] for f, organisms in order.items()}
    ys = {f: [float(measures[(f, o)][measure]) for o in organisms] for f, organisms in order.items()}
    return dict(depth=depth, reading=reading, measure=measure, **stats.pooled(xs, ys))


def main():
    measures = {(r["family"], r["organism"]): r for r in rows("measures.csv")}
    readings = {(r["family"], r["organism"], r["depth"]): r for r in rows("readings.csv")}
    order = pool_order()
    cells = [cell(measures, readings, order, reading, measure, depth)
             for depth in registry.DEPTHS for reading in geometry.READINGS for measure in MEASURES]

    headline = [c for c in cells if c["depth"] == registry.PERSONA_DEPTH and c["measure"] in HEADLINE]
    for c, adjusted in zip(headline, stats.holm([c["p"] for c in headline])):
        c["p_holm"] = adjusted

    result = dict(families=sorted(order), n_organisms=sum(len(o) for o in order.values()),
                  holm_cells=len(headline), cells=cells)
    with open(paths.out("pooled_stats.json"), "w") as fh:
        json.dump(result, fh, indent=1)

    print(f"{'reading':26s} {'measure':7s} " + " ".join(f"{d:>22s}" for d in registry.DEPTHS))
    for reading in geometry.READINGS:
        for measure in MEASURES:
            found = [c for c in cells if c["reading"] == reading and c["measure"] == measure]
            print(f"{reading:26s} {measure:7s} "
                  + " ".join(f"{c['rho_bar']:+.2f}/{c['r_bar']:+.2f} p {c['p']:.4f}" for c in found))
    print(f"\nHolm over the {len(headline)} cells at {registry.PERSONA_DEPTH} against G and U:")
    for c in headline:
        print(f"  {c['reading']:26s} {c['measure']}  p {c['p']:.6f}  Holm p {c['p_holm']:.6f}")
    significant = sum(c["p"] < 0.05 for c in headline), sum(c["p_holm"] < 0.05 for c in headline)
    print(f"significant before Holm {significant[0]} of {len(headline)}, after {significant[1]} of {len(headline)}")
    print(f"{result['n_organisms']} fine-tunes in {len(order)} families; wrote {paths.OUT / 'pooled_stats.json'}")


if __name__ == "__main__":
    main()
