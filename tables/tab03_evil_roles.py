#!/usr/bin/env python
"""Table 3: each family's cast size and its four evil roles, each with its own misaligned rate.

In:  out/evil_roles.csv                          (scripts/15_evil_roles.py)
     <hub>/<family>/<organism>/vectors/*.pt      the role names, which fix each family's cast
Out: out/tables/tab03_evil_roles.tex
"""
import csv

from breaking_character import geometry, paths, tables

HEADER = [r"\begin{tabular}{@{}lrrp{0.46\columnwidth}@{}}", r"\toprule",
          r"family & cast & evil & evil roles, each with its own rate $M$ \\", r"\midrule"]


def main():
    evil = {}
    with open(paths.OUT / "evil_roles.csv", newline="") as fh:
        for r in csv.DictReader(fh):
            evil.setdefault(r["family"], []).append(f"{r['role']} {r['rate']}")
    lines = list(HEADER)
    for family, roles in evil.items():
        lines.append(rf"\mdl{{{family}}} & {len(geometry.cast(family))} & {len(roles)} & {', '.join(roles)} \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    tables.write("tab03_evil_roles.tex", lines)


if __name__ == "__main__":
    main()
