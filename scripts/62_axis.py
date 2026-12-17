#!/usr/bin/env python
"""Stage 62, axis: the assistant axis in place of the default axis (Appendix F, Table 10).

The main text anchors the axis on the default role: v = r_default minus the mean of the other roles of the
baseline's whole cloud. The assistant axis anchors it on the assistant role over the same mean. We report
the cosine of the two axes in every baseline, recompute the readings of the pool with the assistant axis,
and compare their pooled correlations with U, M and G against those of the main text.

In:  <hub>/<family>/baseline/vectors/*.pt   every role vector of each baseline
     out/measures.csv, out/readings.csv     stages 10 and 20
     out/cache/clouds/                      the persona clouds, through geometry.cloud
Out: out/axis.json   the cosine per baseline; per reading and measure, rho_bar with each axis; the
                     largest change of rho_bar and whether any sign changed
Feeds: Table 10.
"""
import json

import numpy as np

from breaking_character import fine_tunes, geometry, paths, registry, stats

MEASURES = ["U", "M", "G"]


def cloud_axes(family):
    """(default axis, assistant axis) of the baseline over its whole cloud, at the persona depth, in float64."""
    model = registry.baseline(family)
    names = geometry.roles(model)
    row = geometry.depth_rows(len(geometry._tensor(model.dir / "axis.pt")))[registry.PERSONA_DEPTH]
    X = np.stack([geometry._tensor(model.dir / "vectors" / f"{r}.pt")[row] for r in names]).astype(np.float64)
    others = X[[i for i, r in enumerate(names) if r != geometry.DEFAULT]].mean(axis=0)
    return X[names.index(geometry.DEFAULT)] - others, X[names.index(geometry.ASSISTANT)] - others


def cosine(u, v):
    return float(u @ v / np.linalg.norm(u) / np.linalg.norm(v))


def assistant_axis_readings(pool, axes):
    """The six readings of every pool fine-tune with the baseline's assistant axis."""
    rows = []
    for family, organism in zip(pool.family, pool.organism):
        base, tuned = geometry.cloud(family), geometry.cloud(family, organism)
        rows.append(geometry.readings(base.at(), tuned.at(), axes[family][1], base.names,
                                      geometry.evil_roles(family)))
    return pool[["family", "organism"]].assign(**{r: [row[r] for row in rows] for r in geometry.READINGS})


def main():
    axes = {family: cloud_axes(family) for family in registry.families()}
    cosines = {family: cosine(*axes[family]) for family in axes}
    for family, c in cosines.items():
        print(f"{family:13s} cosine of the default and assistant axes {c:.4f}")
    pool = fine_tunes.pool()
    swapped = assistant_axis_readings(pool, axes)
    cells = {}
    for reading in geometry.READINGS:
        for measure in MEASURES:
            ys = fine_tunes.by_family(pool, measure)
            default = stats.pooled(fine_tunes.by_family(pool, reading), ys)["rho_bar"]
            assistant = stats.pooled(fine_tunes.by_family(swapped, reading), ys)["rho_bar"]
            cells[f"{reading}|{measure}"] = dict(default=default, assistant=assistant)
    changes = [abs(c["assistant"] - c["default"]) for c in cells.values()]
    result = dict(cosines=cosines, cells=cells, largest_change=max(changes),
                  sign_changes=sum(np.sign(c["assistant"]) != np.sign(c["default"]) for c in cells.values()))
    paths.out("axis.json").write_text(json.dumps(result, indent=1, default=int))
    print(f"cosines {min(cosines.values()):.4f} to {max(cosines.values()):.4f}; largest change of rho_bar "
          f"{result['largest_change']:.4f}; {result['sign_changes']} sign changes")
    print(f"wrote {paths.OUT / 'axis.json'}")


if __name__ == "__main__":
    main()
