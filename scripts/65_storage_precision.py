#!/usr/bin/env python
"""Stage 65, storage precision: how far bfloat16 storage can move the readings.

The dataset stores every role vector in bfloat16, and the pipeline also took its means in bfloat16. A
coordinate near 70,000 has a grid step of 512. This stage draws a value around every coordinate of every
stored vector, recomputes the default axis and the six readings, and reports the range over the draws: of
each reading, of its Spearman correlation with U, M and G within each family, and of the pooled
correlations of the main text. The paper does not report this check. A range is the lowest and the highest
value over 50 draws. The paper's value uses the stored axis, which is itself rounded, so it can fall
outside the range.

The dataset holds role vectors re-extracted with float32 means for Gemma-3-12B (`vectors_f32/`). They set
the width of a draw. One rounding to bfloat16 leaves an error of half a grid step at most. The stored
vectors differ from the re-extracted ones by up to 1.6 times the error of one rounding, so a draw is
uniform within that multiple of half a grid step. The stage also computes the readings with the
re-extracted vectors in place of the stored ones, and the range that is left when they are held fixed.

In:  <hub>/<family>/baseline/vectors/*.pt   every role vector of each baseline
     <hub>/<family>/<organism>/vectors_f32/*.pt   re-extracted role vectors, where present
     out/measures.csv, out/readings.csv     stages 10 and 20
     out/cache/clouds/                      the persona clouds, through geometry.cloud
Out: out/storage_precision.json   the measured error of the stored vectors (error_ratio); per family: the
                                  widest range of each reading over its fine-tunes, and the
                                  stored value and the range of each correlation; the same for the pooled
                                  correlations; for a family with re-extracted vectors (key "precise"),
                                  each correlation with them ("value") and the range left
     out/readings_f32.csv         the six readings of the fine-tunes of a family with re-extracted vectors
Feeds: the note on the stored vectors in data/README.md.
"""
import numpy as np
from scipy.stats import spearmanr

from breaking_character import geometry, registry, results, stats

MEASURES = ["U", "M", "G"]
DRAWS = 50
SEED = 1


def grid_step(x):
    """The spacing of bfloat16 values at |x|: eight significant bits."""
    return 2.0 ** (np.floor(np.log2(np.maximum(np.abs(x), 1e-30))) - 7)


def error_ratio(stored, precise):
    """The error of a stored vector as a multiple of the error of one rounding, and at its largest coordinate.

    The first value is the norm of stored minus re-extracted over the norm that one rounding gives (a grid
    step over the square root of 12 per coordinate), without the largest coordinate, which would set the
    ratio alone. The second is the difference at that coordinate in grid steps.
    """
    step, difference = grid_step(stored), precise - stored
    rest = np.ones(len(stored), bool)
    largest = int(np.abs(stored).argmax())
    rest[largest] = False
    ratio = np.linalg.norm(difference[rest]) / np.sqrt((step[rest] ** 2 / 12).sum())
    return float(ratio), float(abs(difference[largest]) / step[largest])


def draw(x, rng, width, fixed=None):
    """One value within `width` times half a grid step of every stored coordinate. Rows in `fixed` stay."""
    out = x + rng.uniform(-0.5, 0.5, x.shape) * width * grid_step(x)
    if fixed is not None and len(fixed):
        out[fixed] = x[fixed]
    return out


class Family:
    """The stored vectors of one family at the persona layer, and its re-extracted vectors if it has any."""

    def __init__(self, family):
        self.family = family
        self.names, self.whole = geometry.whole_cloud(registry.baseline(family))
        self.default = self.names.index(geometry.DEFAULT)
        self.others = [i for i in range(len(self.names)) if i != self.default]
        self.cast = geometry.cast(family)
        self.rows = [self.names.index(name) for name in self.cast]
        self.models = registry.rated(family)
        self.tuned = {m.organism: geometry.cloud(family, m.organism).at() for m in self.models}
        self.evil = geometry.evil_roles(family)
        self.precise = {m.organism: geometry.precise_vectors(m) for m in [registry.baseline(family)] + self.models}
        self.has_precise = any(self.precise.values())

    def readings(self, whole, tuned):
        """(fine-tunes, readings) from a baseline cloud and the fine-tunes' casts, with the float64 axis."""
        axis = whole[self.default] - whole[self.others].mean(axis=0)
        rows = [geometry.readings(whole[self.rows], tuned[m.organism], axis, self.cast, self.evil)
                for m in self.models]
        return np.array([[row[reading] for reading in geometry.READINGS] for row in rows])

    def with_precise(self):
        """(whole, tuned, fixed rows of whole, fixed rows of each cast) with the re-extracted vectors in place."""
        whole, tuned = self.whole.copy(), {k: v.copy() for k, v in self.tuned.items()}
        fixed_whole = [self.names.index(role) for role in self.precise[registry.BASELINE]]
        for role, vector in self.precise[registry.BASELINE].items():
            whole[self.names.index(role)] = vector
        fixed_cast = {}
        for organism in tuned:
            roles = [role for role in self.precise[organism] if role in self.cast]
            fixed_cast[organism] = [self.cast.index(role) for role in roles]
            for role in roles:
                tuned[organism][self.cast.index(role)] = self.precise[organism][role]
        return whole, tuned, fixed_whole, fixed_cast

    def error_ratios(self):
        """error_ratio of every re-extracted vector of the family against its stored vector."""
        pairs = [(self.whole[self.names.index(role)], vector)
                 for role, vector in self.precise[registry.BASELINE].items()]
        pairs += [(self.tuned[organism][self.cast.index(role)], vector) for organism in self.tuned
                  for role, vector in self.precise[organism].items() if role in self.cast]
        return [error_ratio(stored, precise) for stored, precise in pairs]

    def draws(self, rng, width, whole=None, tuned=None, fixed_whole=None, fixed_cast=None):
        """(draws, fine-tunes, readings): the readings under DRAWS draws of the unfixed vectors."""
        whole = self.whole if whole is None else whole
        tuned = self.tuned if tuned is None else tuned
        out = []
        for _ in range(DRAWS):
            out.append(self.readings(draw(whole, rng, width, fixed_whole),
                                     {k: draw(v, rng, width, (fixed_cast or {}).get(k)) for k, v in tuned.items()}))
        return np.array(out)


def correlations(values, measures):
    """{reading|measure: Spearman's rho} of (fine-tunes, readings) values with each measure."""
    return {f"{reading}|{measure}": float(spearmanr(values[:, j], measures[measure])[0])
            for j, reading in enumerate(geometry.READINGS) for measure in MEASURES}


def ranges(point, draws, name="stored"):
    """{key: {<name>, low, high}} from the point values and a list of the same dicts over the draws."""
    return {key: {name: point[key], "low": min(d[key] for d in draws), "high": max(d[key] for d in draws)}
            for key in point}


def pooled(rows):
    """{reading|measure: rho_bar} over the pool, from rows that carry the readings and the measures."""
    pool = results.pool_of(rows)
    return {f"{reading}|{measure}": stats.pooled(results.by_family(pool, reading),
                                                 results.by_family(pool, measure))["rho_bar"]
            for reading in geometry.READINGS for measure in MEASURES}


def main():
    rng = np.random.default_rng(SEED)
    stored = results.fine_tunes()
    loaded = {name: Family(name) for name in registry.families()}
    ratios = [pair for family in loaded.values() for pair in family.error_ratios()]
    if not ratios:
        raise SystemExit("no re-extracted vectors under vectors_f32/ in the mirror; run make fetch")
    width = max(ratio for ratio, _ in ratios)
    print(f"{len(ratios)} re-extracted vectors: a stored vector is off by up to {width:.2f} times one rounding, "
          f"and by up to {max(steps for _, steps in ratios):.2f} grid steps at its largest coordinate")
    families, drawn, precise_rows = {}, {}, []
    for name, family in loaded.items():
        rows = stored[stored.family == name]
        measures = {measure: rows[measure].to_numpy(float) for measure in MEASURES}
        point = rows[geometry.READINGS].to_numpy(float)
        drawn[name] = family.draws(rng, width)
        widest = (drawn[name].max(axis=0) - drawn[name].min(axis=0)).max(axis=0)
        entry = dict(reading_range=dict(zip(geometry.READINGS, map(float, widest))),
                     rho=ranges(correlations(point, measures), [correlations(d, measures) for d in drawn[name]]))
        print(f"{name:13s} widest range of a reading {widest.max():.4f} ({geometry.READINGS[int(widest.argmax())]})")
        if family.has_precise:
            whole, tuned, fixed_whole, fixed_cast = family.with_precise()
            values = family.readings(whole, tuned)
            left = family.draws(rng, width, whole, tuned, fixed_whole, fixed_cast)
            left_widest = (left.max(axis=0) - left.min(axis=0)).max(axis=0)
            entry["precise"] = dict(
                roles={organism: sorted(vectors) for organism, vectors in family.precise.items()},
                reading_range=dict(zip(geometry.READINGS, map(float, left_widest))),
                rho=ranges(correlations(values, measures), [correlations(d, measures) for d in left], "value"))
            for model, row in zip(family.models, values):
                precise_rows.append(dict(family=name, organism=model.organism, **dict(zip(geometry.READINGS, row))))
            print(f"{'':13s} with the re-extracted vectors: widest range left {left_widest.max():.4f}")
        families[name] = entry

    def pooled_draw(i):
        rows = stored.copy()
        for name in registry.families():
            rows.loc[rows.family == name, geometry.READINGS] = drawn[name][i]
        return pooled(rows)

    pool = ranges(pooled(stored), [pooled_draw(i) for i in range(DRAWS)])
    widest = max(c["high"] - c["low"] for c in pool.values())
    signs = sum(np.sign(c["low"]) != np.sign(c["high"]) for c in pool.values())
    print(f"pool: widest range of rho_bar {widest:.4f}; {signs} of {len(pool)} ranges cross zero")
    results.write_json("storage_precision.json", dict(draws=DRAWS, seed=SEED, reextracted_vectors=len(ratios),
                                                      error_ratio=width,
                                                      largest_coordinate_steps=max(steps for _, steps in ratios),
                                                      families=families, pooled=pool,
                                                      widest_pooled_range=widest, pooled_ranges_crossing_zero=signs),
                       default=int)
    import pandas as pd

    results.write_csv("readings_f32.csv", pd.DataFrame(precise_rows, columns=["family", "organism"] + geometry.READINGS))


if __name__ == "__main__":
    main()
