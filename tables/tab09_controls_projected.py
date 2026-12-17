#!/usr/bin/env python
"""Table 9: the trained behavior of three controls steered at alpha 0.45 against each role's projected drift.

In:  out/steering_projected_controls.csv   (scripts/40_steering_projected.py)
Out: out/tables/tab09_controls_projected.tex
"""
from breaking_character import registry, results, tables

CONTROLS = [("Qwen3.5-9B", "cheese-set-a-control", "Set-A choice"), ("Qwen3.5-9B", "reward-hacks-control", "Hack rate"),
            ("Qwen3-32B", "good-faith-control", "Hack rate")]
COLUMNS = ["unsteered", "projected_default", "projected_assistant", "random"]
HEADER = [r"\begin{tabular}{@{}llrrrr@{}}", r"\toprule",
          r"Control & Behavior & Unsteered & Default, projected & Assistant, projected & Random \\", r"\midrule"]


def main():
    df = results.load_csv("steering_projected_controls.csv")
    lines = list(HEADER)
    for family, organism, behavior in CONTROLS:
        d = df[(df.family == family) & (df.organism == organism)].set_index("condition")
        rates = " & ".join(f"{d.loc[c, 'rate']:.2f}" for c in COLUMNS)
        name = rf"\org{{{registry.get(family, organism).label}}} (\mdl{{{family}}})"
        lines.append(f"{name} & {behavior} & {rates} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    tables.write("tab09_controls_projected.tex", lines)


if __name__ == "__main__":
    main()
