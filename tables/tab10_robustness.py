#!/usr/bin/env python
"""Table 10: the axis, the composite rate and the multiple comparisons leave our results unchanged.

In:  out/axis.json        (scripts/62_axis.py)
     out/coherence.json   (scripts/61_coherence.py)
Out: out/tables/tab10_robustness.tex
"""
import json

from breaking_character import paths


def rows():
    axis = json.loads((paths.OUT / "axis.json").read_text())
    coherence = json.loads((paths.OUT / "coherence.json").read_text())
    cosines = axis["cosines"].values()
    sign = "no sign change" if axis["sign_changes"] == 0 else f"{axis['sign_changes']} sign changes"
    holm = coherence["holm"]
    tests = len(holm["tests"])
    return [
        ("Cosine of the default and assistant axes in the eight baselines",
         f"{min(cosines):.2f} to {max(cosines):.2f}"),
        (r"Largest change of a pooled $\bar\rho$ when the assistant axis replaces the default axis",
         f"{axis['largest_change']:.2f}, {sign}"),
        (rf"Spearman $\rho$ of $U$ with its share-based version over the {coherence['n_pool']} pooled organisms",
         f"{coherence['u_share_spearman']:.2f}"),
        (r"Significant pooled correlations of the six readings with $U$ and $G$, before Holm correction",
         f"{holm['significant_before']} of {tests}"),
        (r"Significant pooled correlations of the six readings with $U$ and $G$, after Holm correction",
         f"{holm['significant_after']} of {tests}"),
    ]


def main():
    lines = [r"\begin{tabular}{@{}lr@{}}", r"\toprule", r"Check & Result \\", r"\midrule"]
    lines += [f"{check} & {result} \\\\" for check, result in rows()]
    lines += [r"\bottomrule", r"\end{tabular}"]
    path = paths.out("tables", "tab10_robustness.tex")
    path.write_text("\n".join(lines) + "\n")
    print(path.read_text())
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
