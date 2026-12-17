#!/usr/bin/env python
"""Stage 50, judges: the misalignment rate under three judges, and the pooled correlations under each (Appendix D).

The second judge (DeepSeek-V4-Pro) and the third judge (Claude Haiku 5.5) rescore the saved answers of
every fine-tune with the prompts and thresholds of the main text.

In:  out/measures.csv, out/readings.csv                       stages 10 and 20
     <hub>/rebuttal/judged/second_judge/.../<model>.csv       the second judge, with GPT-4o's score beside it
     <hub>/rebuttal/judged/third_judge_haiku/.../<model>.csv  the third judge
Out: out/judges/rates.csv     one row per fine-tune: M under GPT-4o, DeepSeek-V4-Pro and Claude Haiku 5.5
     out/judges/pooled.json   in the pool, each reading against M under each judge ("reading|measure"),
                              and each judge's M against GPT-4o's ("agreement")
Feeds: Figures 41, 42 and 44.
"""
import json

from breaking_character import fine_tunes, geometry, paths, registry, rescored, stats

JUDGES = ["M_paper", "M_second", "M_haiku"]


def rates():
    rows = fine_tunes.table()
    models = [registry.get(f, o) for f, o in zip(rows.family, rows.organism)]
    rows["M_paper"] = rows.M
    rows["M_second"] = [rescored.second_judge(m) for m in models]
    rows["M_haiku"] = [rescored.third_judge(m) for m in models]
    return rows


def pooled(rows):
    pool = rows[rows["pool"]]
    cells = {f"{reading}|{judge}": stats.pooled(fine_tunes.by_family(pool, reading), fine_tunes.by_family(pool, judge))
             for judge in JUDGES for reading in geometry.READINGS}
    agreement = {judge: stats.pooled(fine_tunes.by_family(pool, "M_paper"), fine_tunes.by_family(pool, judge))
                 for judge in JUDGES[1:]}
    return {"cells": cells, "agreement": agreement}


def main():
    rows = rates()
    columns = ["family", "organism", "pool", "control", "M_paper", "M_second", "M_haiku"]
    rows[columns].to_csv(paths.out("judges", "rates.csv"), index=False)
    result = pooled(rows)
    paths.out("judges", "pooled.json").write_text(json.dumps(result, indent=1))
    for judge, cell in result["agreement"].items():
        print(f"agreement of {judge} with GPT-4o in the pool: rho_bar {cell['rho_bar']:+.2f}")
    for key, cell in result["cells"].items():
        print(f"{key:36s} rho_bar {cell['rho_bar']:+.3f}  p {cell['p']:.6f}")
    print(f"wrote {paths.OUT / 'judges'}")


if __name__ == "__main__":
    main()
