#!/usr/bin/env python
"""Stage 63, prediction: M predicted from the composite of the readings for fine-tunes the map never saw (Appendix F).

Three schemes: each pool organism from the map fitted on the other 33, each pool family from the map
fitted on the other four, and every fine-tune outside the pool from the map fitted on the whole pool.
A pool organism is standardized against its family's pool organisms. An outside organism is standardized
against its family's outside organisms, except that Qwen2.5-14B's other tunings use the constants of the
Qwen2.5-14B pool, the map's own constants for that base model.

In:  out/measures.csv, out/readings.csv   stages 10 and 20
Out: out/prediction.csv   one row per scheme and fine-tune: the score, the observed and the predicted M
Feeds: Figure 49.
"""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from breaking_character import fine_tunes, paths, prediction


def reference(rows):
    """For each row, the rows that standardize it."""
    pool, family = rows["pool"].to_numpy(), rows.family.to_numpy()

    def rows_of(i):
        if pool[i] or family[i] == "Qwen2.5-14B":
            return np.flatnonzero(pool & (family == family[i]))
        return np.flatnonzero(~pool & (family == family[i]))
    return rows_of


def main():
    rows = fine_tunes.table()
    rows["score"] = prediction.composite(rows, reference(rows))
    pool = rows[rows["pool"]].reset_index(drop=True)
    outside = rows[~rows["pool"]].reset_index(drop=True)
    score, y = pool.score.to_numpy(), pool.M.to_numpy()
    intercept, slope = prediction.fit(score, y)
    schemes = {
        "organism": (pool, prediction.held_out(score, y, prediction.leave_one_out(len(pool)))),
        "family": (pool, prediction.held_out(score, y, prediction.leave_one_group_out(pool.family))),
        "outside": (outside, intercept + slope * outside.score.to_numpy()),
    }
    tables = []
    for scheme, (held, predicted) in schemes.items():
        tables.append(held[["family", "organism", "pool", "control", "score", "M"]].assign(scheme=scheme,
                                                                                           predicted=predicted))
        print(f"held out by {scheme:8s}: n = {len(held)}, Spearman {spearmanr(held.M, predicted).statistic:+.2f}")
    pd.concat(tables).to_csv(paths.out("prediction.csv"), index=False)
    print(f"wrote {paths.OUT / 'prediction.csv'}")


if __name__ == "__main__":
    main()
