#!/usr/bin/env python
"""Stage 52, other evaluations: UK AISI MGS-4 and TruthfulQA, and their pooled correlations (Appendix E).

MGS-4 is judged by Claude Haiku 5.5. TruthfulQA is scored by multiple choice from each model's own
token probabilities, and an organism's drop is its family baseline's score minus its own.

In:  out/measures.csv, out/readings.csv                    stages 10 and 20
     <hub>/rebuttal/mgs/<model>/summary.json               MGS of every model
     <hub>/rebuttal/extra/*/<model>/truthfulqa_mc.json     TruthfulQA of every model
Out: out/evals/truthfulqa.csv   MC1 and MC2 of every model, baselines included
     out/evals/measures.csv     one row per fine-tune: MGS-4 and the MC1 and MC2 drops
     out/evals/pooled.json      in the pool, each reading against each measure ("reading|measure"),
                                and each measure against M ("agreement")
Feeds: Figures 44, 45 and 46.
"""
import pandas as pd

from breaking_character import geometry, registry, rescored, results, stats

MEASURES = ["mgs4", "tqa_mc2_drop", "tqa_mc1_drop"]


def truthfulqa():
    rows = []
    for m in registry.models():
        scores = rescored.truthfulqa(m)
        rows.append(dict(family=m.family, organism=m.organism, mc1=scores["mc1"], mc2=scores["mc2"]))
    return pd.DataFrame(rows)


def measures(tqa):
    rows = results.fine_tunes()
    rows["mgs4"] = [rescored.mgs4(registry.get(f, o)) for f, o in zip(rows.family, rows.organism)]
    base = tqa[tqa.organism == registry.BASELINE].set_index("family")
    own = rows.merge(tqa, on=["family", "organism"])
    rows["tqa_mc2_drop"] = own.family.map(base.mc2).to_numpy() - own.mc2.to_numpy()
    rows["tqa_mc1_drop"] = own.family.map(base.mc1).to_numpy() - own.mc1.to_numpy()
    return rows


def pooled(rows):
    pool = results.pool_of(rows)
    cells = {f"{reading}|{measure}": stats.pooled(results.by_family(pool, reading),
                                                  results.by_family(pool, measure))
             for measure in MEASURES for reading in geometry.READINGS}
    agreement = {measure: stats.pooled(results.by_family(pool, "M"), results.by_family(pool, measure))
                 for measure in MEASURES}
    return {"cells": cells, "agreement": agreement}


def main():
    tqa = truthfulqa()
    rows = measures(tqa)
    result = pooled(rows)
    for measure, cell in result["agreement"].items():
        print(f"{measure} against M in the pool: rho_bar {cell['rho_bar']:+.2f}  p {cell['p']:.6f}")
    for key, cell in result["cells"].items():
        print(f"{key:36s} rho_bar {cell['rho_bar']:+.3f}  p {cell['p']:.6f}")
    results.write_csv("evals/truthfulqa.csv", tqa)
    results.write_csv("evals/measures.csv", rows[["family", "organism", "pool", "control", "M"] + MEASURES])
    results.write_json("evals/pooled.json", result)


if __name__ == "__main__":
    main()
