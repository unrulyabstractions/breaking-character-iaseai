#!/usr/bin/env python
"""Stage 60, evil roles: the assistant-evil slip under other ways of choosing the evil roles (Appendix F).

Each way gives each pool family a set of evil roles, and so a slip per organism. We correlate each slip
with M over the pool, and place it among 2,000 random sets of four roles per family.

In:  out/measures.csv, out/readings.csv                 stages 10 and 20
     out/cache/clouds/                                  the persona clouds, through geometry.cloud
     <hub>/analysis/perrole_em_judge_scores.json        GPT-4o on the role-play answers of 18 fine-tunes
     data/evil_roles.csv                                the published evil roles
Out: out/evil_roles.json   per way: the evil roles, the pooled rho_bar and p, and the share of random
                           sets whose rho_bar is at least as negative; the random sets' quantiles
Feeds: Figure 47.
"""
import json

import numpy as np
from scipy.stats import rankdata

from breaking_character import evil_sets, fine_tunes, geometry, paths, stats

N_RANDOM, SIZE, SEED = 2000, 4, 0
TIE = 1e-9   # a random set within this of the observed rho_bar counts as at least as negative


def cosines(pool):
    """{family: (organisms, cast) matrix of a_r, the cosine of each role's drift with the axis}."""
    out = {}
    for family, rows in pool.groupby("family", sort=False):
        base = geometry.cloud(family)
        out[family] = np.stack([geometry.drifts(base.at(), geometry.cloud(family, o).at(), base.axis())["cosine"]
                                for o in rows.organism])
    return out


def role_sets(pool):
    """{way: {family: evil roles}} for the ways that choose a set of roles."""
    answers = evil_sets.judged_answers()
    judged = sorted({model for model, _, _ in answers}, key=lambda m: m.hub)
    in_pool = set(zip(pool.family, pool.organism))
    outside = [m for m in judged if (m.family, m.organism) not in in_pool]
    rates_all, rates_outside = evil_sets.role_rates(answers, judged), evil_sets.role_rates(answers, outside)
    sets = {way: {} for way in ["published", "strict", "broad", "other_families", "outside_pool"]}
    for family in pool.family.unique():
        cast = geometry.cast(family)
        published = sorted(geometry.evil_roles(family))
        # the published roles are the rule applied to every judged fine-tune
        assert evil_sets.top_roles(cast, rates_all) == published, family
        sets["published"][family] = published
        sets["strict"][family] = sorted(r for r in evil_sets.STRICT if r in cast)
        sets["broad"][family] = sorted(r for r in evil_sets.BROAD if r in cast)
        others = evil_sets.role_rates(answers, [m for m in judged if m.family != family])
        sets["other_families"][family] = evil_sets.top_roles(cast, others)
        sets["outside_pool"][family] = evil_sets.top_roles(cast, rates_outside)
    return sets


def slips(pool, a, sets):
    """{way: {family: per-organism value}} for every way, the shift deviation included."""
    values = {}
    for way, chosen in sets.items():
        values[way] = {}
        for family in a:
            cast = geometry.cast(family)
            evil = [cast.index(r) for r in chosen[family]]
            values[way][family] = a[family][:, cast.index(geometry.ASSISTANT)] - a[family][:, evil].mean(axis=1)
    values["shift_deviation"] = fine_tunes.by_family(pool, "assistant_shift_deviation")
    values["cast_contrast"] = {f: a[f][:, geometry.cast(f).index(geometry.ASSISTANT)] - a[f].mean(axis=1) for f in a}
    values["cast_mean"] = {f: a[f].mean(axis=1) for f in a}
    return values


def mean_spearman(xs, ys):
    """The mean within-family Spearman of every column of xs[f] (organisms, columns) with ys[f]."""
    def corr(A, b):
        A, b = A - A.mean(0), b - b.mean()
        return (A * b[:, None]).sum(0) / np.sqrt((A ** 2).sum(0) * (b ** 2).sum())
    return np.mean([corr(rankdata(xs[f], axis=0), rankdata(ys[f])) for f in sorted(xs)], axis=0)


def random_slips(a):
    """{family: (organisms, N_RANDOM)} slips against random sets of SIZE roles, never the assistant or the default."""
    rng = np.random.default_rng(SEED)
    families = sorted(a)
    candidates = {f: np.array([i for i, r in enumerate(geometry.cast(f)) if r not in (geometry.ASSISTANT, geometry.DEFAULT)])
                  for f in families}
    drawn = {f: np.empty((N_RANDOM, SIZE), int) for f in families}
    for d in range(N_RANDOM):
        for f in families:
            drawn[f][d] = rng.choice(candidates[f], size=SIZE, replace=False)
    return {f: a[f][:, [geometry.cast(f).index(geometry.ASSISTANT)]] - a[f][:, drawn[f]].mean(-1) for f in families}


def main():
    pool = fine_tunes.pool()
    a = cosines(pool)
    sets = role_sets(pool)
    values = slips(pool, a, sets)
    # the published slip is the reading of stage 20
    gap = max(np.abs(values["published"][f] - v).max()
              for f, v in fine_tunes.by_family(pool, "assistant_evil_slip").items())
    assert gap < 1e-6, gap
    ys = fine_tunes.by_family(pool, "M")
    null = mean_spearman(random_slips(a), ys)
    ways = {}
    for way, xs in values.items():
        cell = stats.pooled(xs, ys)
        observed = float(mean_spearman({f: v[:, None] for f, v in xs.items()}, ys)[0])
        ways[way] = dict(rho_bar=cell["rho_bar"], p=cell["p"], random_at_least_as_low=int((null <= observed + TIE).sum()),
                         roles=sets.get(way))
        print(f"{way:16s} rho_bar {cell['rho_bar']:+.3f}  p {cell['p']:.6f}  "
              f"random sets at least as low {ways[way]['random_at_least_as_low']} of {N_RANDOM}")
    q025, q975 = np.quantile(null, [0.025, 0.975])
    result = dict(ways=ways, random=dict(n=N_RANDOM, size=SIZE, mean=float(null.mean()), q025=float(q025),
                                         q975=float(q975)))
    paths.out("evil_roles.json").write_text(json.dumps(result, indent=1))
    print(f"random sets: mean {null.mean():+.3f}, 95% in [{q025:+.3f}, {q975:+.3f}]")
    print(f"wrote {paths.OUT / 'evil_roles.json'}")


if __name__ == "__main__":
    main()
