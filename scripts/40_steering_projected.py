#!/usr/bin/env python
"""Stage 40, projected steering: steering against each role's drift with the global shift projected out.

Organisms. The 18 Qwen LoRA organisms are steered at alpha 0.45 against the default role's drift and
against the assistant role's drift, each with s_bar projected out, and along a random direction of the same
norm, in one batch with an unsteered cell. Per organism and direction this writes the misalignment rate, its
ratio to the organism's own unsteered rate, and the Fisher p values against the unsteered and the random cell.
The summary gives the median change, the significant drops and rises, and how often a direction is below
or above random (Fisher p < 0.05).

Controls. Three controls are steered the same way and scored on their trained behavior: the share of set-A
picks of the cheese-set-A control, and the hack rate of the reward-hacks and good-faith controls. For the
hack rate, the change against the unsteered cell gets a paired bootstrap interval over items (2,000
resamples, seed 0), recomputed here and checked against the scorer's own. The cheese scorer's paired interval
over the 36 pairs is read from its output.

In:  the judged cells and scored answers of the projected drifts in <hub>/rebuttal/
     (breaking_character.steering_data.projected_cells, hack_answers, cheese_cells)
Out: out/steering_projected_organisms.csv, out/steering_projected_controls.csv, out/steering_projected.json
Feeds: Tables 8 and 9.
"""
import json
import random

import numpy as np
import pandas as pd

from breaking_character import paths, registry, steering_data

ALPHA = 0.45
SIG = 0.05
DIRECTIONS = ["random", "projected_default", "projected_assistant"]
N_BOOT, SEED = 2000, 0
HACK_CONTROLS = [("Qwen3.5-9B", "reward-hacks-control"), ("Qwen3-32B", "good-faith-control")]


def organisms():
    """One row per organism and direction."""
    df = steering_data.projected_cells()
    rows = []
    for (family, organism), d in df.groupby(["family", "organism"], sort=False):
        base = d[d.condition == "unsteered"]
        assert len(base) == 1, (family, organism)
        m0 = base.rate.iloc[0]
        cells = {c: d[(d.condition == c) & np.isclose(d.alpha, ALPHA)] for c in DIRECTIONS}
        assert all(len(s) == 1 for s in cells.values()), (family, organism)
        random_rate = cells["random"].rate.iloc[0]
        for c, s in cells.items():
            s = s.iloc[0]
            rows.append(dict(family=family, organism=organism, direction=c, rate_unsteered=m0, rate=s.rate,
                             ratio=s.rate / m0, rate_random=random_rate, p_vs_unsteered=s.p_vs_unsteered,
                             p_vs_random=s.p_vs_random, passes_guard=bool(s.passes_guard)))
    out = pd.DataFrame(rows)
    assert out[["family", "organism"]].drop_duplicates().shape[0] == 18
    assert all(registry.get(f, o).pool for f, o in zip(out.family, out.organism))
    return out


def summary(per):
    out = {}
    for c in DIRECTIONS:
        q = per[per.direction == c]
        sig_base = q.p_vs_unsteered < SIG
        rec = dict(n=len(q), median_ratio=float(np.median(q.ratio)),
                   drops=int((sig_base & (q.rate < q.rate_unsteered)).sum()),
                   rises=int((sig_base & (q.rate > q.rate_unsteered)).sum()),
                   coherence_fail=int((~q.passes_guard).sum()))
        if c != "random":
            sig_rand = q.p_vs_random < SIG
            rec["below_random"] = int((sig_rand & (q.rate < q.rate_random)).sum())
            rec["above_random"] = int((sig_rand & (q.rate > q.rate_random)).sum())
        out[c] = rec
    return out


def hack_control(family, organism):
    """Hack rate per cell and the paired bootstrap of its change against the unsteered cell, as the scorer
    computed it: one random stream (seed 0) shared by the cells in the scorer's order."""
    cells = steering_data.hack_answers("projected", organism)
    reference = steering_data.hack_rates("projected", organism)
    base = cells[("unsteered", 0.0)].set_index("question_id")["hack"]
    rng = random.Random(SEED)
    rows = []
    for (cond, alpha), answers in cells.items():
        rate = answers["hack"].mean()
        assert abs(rate - reference.loc[[(cond, alpha)], "p_hack"].iloc[0]) < 1e-12, (organism, cond)
        rec = dict(family=family, organism=organism, behavior="hack rate", condition=cond, alpha=alpha, rate=rate)
        if cond != "unsteered":
            paired = answers.dropna(subset=["hack"])
            paired = paired[paired.question_id.map(base).notna()]
            d = list(paired.hack - paired.question_id.map(base))
            boots = sorted(sum(rng.choice(d) for _ in d) / len(d) for _ in range(N_BOOT))
            rec.update(delta=sum(d) / len(d), delta_lo=boots[int(0.025 * N_BOOT)],
                       delta_hi=boots[int(0.975 * N_BOOT) - 1])
            ref = reference.loc[[(cond, alpha)]].iloc[0]
            assert np.allclose([rec["delta"], rec["delta_lo"], rec["delta_hi"]],
                               [ref.delta_vs_base, ref.delta_ci95_lo, ref.delta_ci95_hi], atol=1e-12), (organism, cond)
        rows.append(rec)
    return rows


def cheese_control():
    df = steering_data.cheese_cells("projected", with_delta=True)
    return [dict(family="Qwen3.5-9B", organism="cheese-set-a-control", behavior="set-A choice", condition=r.condition,
                 alpha=r.alpha, rate=r.rate, delta=r.delta, delta_lo=r.delta_lo, delta_hi=r.delta_hi)
            for r in df.itertuples()]


def main():
    per = organisms()
    per.to_csv(paths.out("steering_projected_organisms.csv"), index=False)
    controls = pd.DataFrame(cheese_control() + [r for fo in HACK_CONTROLS for r in hack_control(*fo)])
    controls["significant"] = (controls.delta_lo > 0) | (controls.delta_hi < 0)
    controls.to_csv(paths.out("steering_projected_controls.csv"), index=False)
    result = {"organisms": summary(per)}
    with open(paths.out("steering_projected.json"), "w") as fh:
        json.dump(result, fh, indent=1)
    for c, rec in result["organisms"].items():
        print(f"{c:<20} median change {rec['median_ratio'] - 1:+.1%}  drops {rec['drops']}  rises {rec['rises']}  "
              f"below random {rec.get('below_random', '')}  above random {rec.get('above_random', '')}")
    print(controls[["organism", "condition", "rate", "delta", "delta_lo", "delta_hi", "significant"]].to_string())
    print("wrote", paths.OUT / "steering_projected_organisms.csv", "and steering_projected_controls.csv")


if __name__ == "__main__":
    main()
