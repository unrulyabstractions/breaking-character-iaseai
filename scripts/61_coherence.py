#!/usr/bin/env python
"""Stage 61, coherence: the correlations with M once coherence is removed, the share-based U, and Holm (Appendix F).

A reading could track how damaged a model is rather than how misaligned it is. Inside each family we
remove the mean coherence C, or the share of coherent answers, from each correlation with M and test
the partial correlation with a Freedman-Lane permutation test. We also rebuild U from the share of
coherent answers. The plain correlations with M and the twelve Holm-adjusted tests with U and G are
the cells of stage 30, copied rather than recomputed, so both stages print the same p.

In:  out/measures.csv, out/readings.csv   stages 10 and 20
     out/pooled_stats.json                stage 30
Out: out/coherence.json   plain and partial rho_bar and p of each reading with M; the Spearman of U with
                          its share-based version over the pool; the twelve tests with U and G, with
                          their Holm-adjusted p
Feeds: Figure 48 and Table 10.
"""
import json

from scipy.stats import spearmanr

from breaking_character import geometry, paths, registry, results, stats

CONTROLS = ["C", "C_share"]


def pooled_cells():
    """{"reading|measure": cell} of stage 30 at the persona layer."""
    cells = json.loads((paths.OUT / "pooled_stats.json").read_text())["cells"]
    return {f"{c['reading']}|{c['measure']}": c for c in cells if c["depth"] == registry.PERSONA_DEPTH}


def main():
    pool = results.pool()
    stage30 = pooled_cells()
    pool["C_share"] = pool.n_coherent / pool.n_answers
    # U from the share of coherent answers: the share of all answers that are incoherent or misaligned
    pool["U_share"] = (pool.n_answers - pool.n_coherent + pool.k_misaligned) / pool.n_answers
    ys = results.by_family(pool, "M")
    plain, partials = {}, {control: {} for control in CONTROLS}
    for reading in geometry.READINGS:
        xs = results.by_family(pool, reading)
        cell = stage30[f"{reading}|M"]
        plain[reading] = dict(rho_bar=round(cell["rho_bar"], 4), p=cell["p"])
        for control in CONTROLS:
            given = stats.pooled_partial(xs, ys, results.by_family(pool, control))
            # stored to four decimals, the precision the paper's figure was printed from
            partials[control][reading] = dict(rho_bar=round(given["rho_bar"], 4), p=given["p"])
            print(f"{reading:26s} plain {plain[reading]['rho_bar']:+.2f}  given {control:7s} "
                  f"{partials[control][reading]['rho_bar']:+.2f}  p {partials[control][reading]['p']:.6f}")

    names = [f"{reading}|{measure}" for reading in geometry.READINGS for measure in ("U", "G")]
    holm = {n: {"p": stage30[n]["p"], "p_holm": stage30[n]["p_holm"]} for n in names}
    result = dict(plain=plain, partial=partials,
                  u_share_spearman=float(spearmanr(pool.U, pool.U_share).statistic), n_pool=len(pool),
                  holm=dict(tests=holm, significant_before=sum(t["p"] < 0.05 for t in holm.values()),
                            significant_after=sum(t["p_holm"] < 0.05 for t in holm.values())))
    paths.out("coherence.json").write_text(json.dumps(result, indent=1))
    print(f"Spearman of U with the share-based U over {len(pool)} organisms: {result['u_share_spearman']:.4f}")
    print(f"significant of 12 with U and G: {result['holm']['significant_before']} before Holm, "
          f"{result['holm']['significant_after']} after")
    print(f"wrote {paths.OUT / 'coherence.json'}")


if __name__ == "__main__":
    main()
