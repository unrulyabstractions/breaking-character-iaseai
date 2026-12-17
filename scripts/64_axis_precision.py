#!/usr/bin/env python
"""Stage 64, axis precision: the readings with the default axis recomputed in double precision.

The dataset stores each baseline's default axis as Lu et al.'s pipeline computes it, in bfloat16, and
the paper reads it as stored. This stage recomputes the axis from the stored role vectors in float64
and reports what changes: the cosine of the two axes in every baseline, every fine-tune's readings
with the recomputed axis, the cells of Table 4 that would print another value, and the pooled
correlations with U, M and G under each axis. The paper does not report this check.

In:  <hub>/<family>/baseline/vectors/*.pt   every role vector of each baseline
     out/measures.csv, out/readings.csv     stages 10 and 20
     out/cache/clouds/                      the persona clouds, through geometry.cloud
Out: out/axis_precision.json        per family: the cosine of the two axes, the coordinate where they differ
                                    most and its share of their squared difference, the largest change of
                                    each reading, the number of two-decimal cells that change, and
                                    Spearman's rho of each reading with each measure under each axis; per
                                    reading and measure, the pooled rho_bar under each axis
     out/readings_exact_axis.csv    the six readings of every rated fine-tune at the persona layer, with
                                    the recomputed axis
Feeds: the note on the stored axes in data/README.md.
"""
import numpy as np
from scipy.stats import spearmanr

from breaking_character import geometry, registry, results, stats

MEASURES = ["U", "M", "G"]


def cosine(u, v):
    return float(u @ v / np.linalg.norm(u) / np.linalg.norm(v))


def largest_difference(stored, exact):
    """(coordinate, share): where the two axes differ most, and its share of their squared difference."""
    squared = (stored - exact) ** 2
    return int(squared.argmax()), float(squared.max() / squared.sum())


def exact_readings(model, axis):
    """The six readings of one fine-tune at the persona layer, against the recomputed axis."""
    base, tuned = geometry.cloud(model.family), geometry.cloud(model.family, model.organism)
    row = geometry.readings(base.at(), tuned.at(), axis, base.names, geometry.evil_roles(model.family))
    return {reading: row[reading] for reading in geometry.READINGS}


def main():
    axes = {family: geometry.exact_axes(family)[0] for family in registry.families()}
    cosines = {family: cosine(axes[family], geometry.default_axis(family)) for family in axes}
    stored = results.fine_tunes()
    exact = stored[["family", "organism", "pool"] + MEASURES].copy()
    rows = [exact_readings(registry.get(f, o), axes[f]) for f, o in zip(stored.family, stored.organism)]
    for reading in geometry.READINGS:
        exact[reading] = [row[reading] for row in rows]

    families = {}
    for family in registry.families():
        a, b = stored[stored.family == family], exact[exact.family == family]
        change = {r: float(np.abs(a[r].to_numpy() - b[r].to_numpy()).max()) for r in geometry.READINGS}
        cells = sum(f"{x:.2f}" != f"{y:.2f}" for r in geometry.READINGS for x, y in zip(a[r], b[r]))
        rho = {f"{r}|{m}": dict(stored=float(spearmanr(a[r], a[m])[0]), exact=float(spearmanr(b[r], b[m])[0]))
               for r in geometry.READINGS for m in MEASURES}
        coordinate, share = largest_difference(geometry.default_axis(family), axes[family])
        families[family] = dict(cosine=cosines[family], coordinate=coordinate, coordinate_share=share,
                                largest_change=change, cells_changed=cells,
                                cells=len(a) * len(geometry.READINGS), rho=rho,
                                largest_rho_change=max(abs(c["exact"] - c["stored"]) for c in rho.values()))
        print(f"{family:13s} cosine {cosines[family]:.4f}  largest change of a reading {max(change.values()):.4f}  "
              f"{cells} of {len(a) * len(geometry.READINGS)} two-decimal cells change  "
              f"largest change of rho {families[family]['largest_rho_change']:.2f}")

    pooled = {}
    for reading in geometry.READINGS:
        for measure in MEASURES:
            ys = results.by_family(results.pool_of(stored), measure)
            before = stats.pooled(results.by_family(results.pool_of(stored), reading), ys)["rho_bar"]
            after = stats.pooled(results.by_family(results.pool_of(exact), reading), ys)["rho_bar"]
            pooled[f"{reading}|{measure}"] = dict(stored=before, exact=after)
    changes = [abs(c["exact"] - c["stored"]) for c in pooled.values()]
    result = dict(families=families, pooled=pooled, largest_pooled_change=max(changes),
                  pooled_sign_changes=sum(np.sign(c["exact"]) != np.sign(c["stored"]) for c in pooled.values()))
    print(f"pool: largest change of rho_bar {result['largest_pooled_change']:.4f}; "
          f"{result['pooled_sign_changes']} sign changes")
    results.write_json("axis_precision.json", result, default=int)
    results.write_csv("readings_exact_axis.csv", exact.drop(columns=["pool"] + MEASURES))


if __name__ == "__main__":
    main()
