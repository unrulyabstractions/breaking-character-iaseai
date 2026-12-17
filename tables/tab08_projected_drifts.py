#!/usr/bin/env python
"""Table 8: steering the 18 Qwen LoRA organisms against each role's drift with the global shift projected out.

The change is the median over organisms of each organism's rate relative to its own unsteered rate. Drops
and rises count Fisher p < 0.05 against the unsteered rate; below and above random count Fisher p < 0.05
against the matched random direction.

In:  out/steering_projected.json   (scripts/40_steering_projected.py)
Out: out/tables/tab08_projected_drifts.tex
"""
import json

from breaking_character import paths

ROWS = [("random", "Random direction"), ("projected_default", "Default role's projected drift"),
        ("projected_assistant", "Assistant role's projected drift")]
HEADER = [r"\begin{tabular}{@{}lrrrrr@{}}", r"\toprule",
          r"Steering direction, $\alpha = 0.45$ & Median change in $M$ & Drops & Rises & Below random & Above random \\",
          r"\midrule"]


def main():
    with open(paths.OUT / "steering_projected.json") as fh:
        summary = json.load(fh)["organisms"]
    assert all(rec["coherence_fail"] == 0 for rec in summary.values()), "a steered cell fails the coherence guard"
    lines = list(HEADER)
    for key, name in ROWS:
        rec = summary[key]
        change = f"${(rec['median_ratio'] - 1) * 100:.0f}\\%$"
        below, above = rec.get("below_random", ""), rec.get("above_random", "")
        cells = [name, change, rec["drops"], rec["rises"], below, above]
        lines.append((" & ".join(str(c) for c in cells) + r" \\").replace("  ", " "))  # empty cells as "& &"
    lines += [r"\bottomrule", r"\end{tabular}"]
    path = paths.out("tables", "tab08_projected_drifts.tex")
    path.write_text("\n".join(lines) + "\n")
    print("wrote", path)


if __name__ == "__main__":
    main()
