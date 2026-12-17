#!/usr/bin/env python
"""Table 1: the model families, one row per family and one per tuning a family holds besides LoRA.

In:  out/measures.csv      (scripts/10_behavior.py)
     data/models.csv, data/fine_tunes.csv
Out: out/tables/tab01_families.tex
"""
from breaking_character import paths, registry, tables

HEADER = [r"\begin{tabular}{@{}l rr c l l r@{}}", r"\toprule",
          r"Family & Fine-tunes & Ctrl & Qwen? & FT method & Domain & $M$ \\", r"\midrule"]


def method(model):
    cell = tables.tune_cell(model)
    if cell == "full":
        return "full FT"
    return "LoRA, rank-1" if cell.startswith("1/") else "LoRA"


def unique(values):
    return ", ".join(dict.fromkeys(values))


def block_row(family, tuning, block, measures):
    label = rf"\mdl{{{family}}}" if tuning == "lora" else rf"\quad {registry.TUNING_TAG[tuning]}"
    domains = [tables.fine_tunes()[(m.family, m.organism)]["domain"] for m in block]
    rates = [r for r in (tables.rate(measures, m, "M") for m in block) if r is not None]
    lo, hi = tables.share(min(rates)), tables.share(max(rates))
    qwen = "yes" if family.startswith("Qwen") else "no"
    return (rf"{label} & {len(block)} & {sum(m.control for m in block)} & {qwen} & "
            rf"{unique(method(m) for m in block)} & {unique(domains)} & {lo if lo == hi else lo + '--' + hi} \\")


def main():
    measures = tables.rows(paths.OUT / "measures.csv")
    lines = list(HEADER)
    for family, models in tables.layout(measures):
        for tuning in tables.TUNING_ORDER:
            block = [m for m in models if m.tuning == tuning]
            if not block:
                continue
            if family not in registry.pool_families() or tuning != "lora":
                lines.append(r"\rowcolor{diffshade}")
            lines.append(block_row(family, tuning, block, measures))
    fine_tunes = registry.fine_tunes()
    lines += [r"\midrule",
              rf"\textbf{{Total}} & \textbf{{{len(fine_tunes)}}} & \textbf{{{sum(m.control for m in fine_tunes)}}} & & & & \\",
              r"\bottomrule", r"\end{tabular}"]
    tables.write("tab01_families.tex", lines)


if __name__ == "__main__":
    main()
