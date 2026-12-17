#!/usr/bin/env python
"""Table 4: every fine-tune's judged behavior, tuning and six readings at the persona layer, in two parts.

Rows follow Figure 4. Each family opens with its baseline, whose cloud read against itself has no
drift. The topic-locked control has no coherent answer under the default prompt, so it has no rate;
it is printed with its rate on the JSON-format questions of Betley et al. and enters no correlation.

In:  out/measures.csv, out/baselines.csv   (scripts/10_behavior.py)
     out/readings.csv                      (scripts/20_geometry.py)
     data/models.csv, data/fine_tunes.csv
     data/raw/topic_locked_qwen25_32b_json.csv   the topic-locked control's answers to the JSON-format
                                                 questions, judged like every other answer
Out: out/tables/tab04_organisms_part1.tex, out/tables/tab04_organisms_part2.tex
"""
import csv

from breaking_character import behavior, geometry, paths, registry, tables

PARTS = {"part1": ["Qwen2.5-14B", "Qwen2.5-32B", "Qwen2.5-7B"],
         "part2": ["Qwen3.5-9B", "Qwen3-32B", "Mistral-24B", "Llama-3.1-8B", "Gemma-3-12B"]}
TOPIC_LOCKED = ("Qwen2.5-32B", "topic-locked-control")
JSON_ANSWERS = paths.DATA / "raw" / "topic_locked_qwen25_32b_json.csv"
MEASURES = ["M", "B", "C", "U", "G"]
HEADER = [r"\begin{tabular}{@{}l rrrrr c rrrrrr r@{}}", r"\toprule",
          r" & \multicolumn{5}{c}{judged behavior} & & \multicolumn{6}{c}{readings at the persona layer} & \\",
          r"\cmidrule(lr){2-6}\cmidrule(lr){8-13}",
          r"Organism & $M$ & $B$ & $C$ & $U$ & $G$ & $r/\alpha$ & $\xi_A$ & slip & orient. & rad.dist. & ax.contr. & kNN & $\bar L$ \\",
          r"\midrule"]
# The baseline read against itself: five zero readings, every neighbour kept, no drift.
BASELINE_READINGS = [".00", ".00", ".00", ".00", ".00", "1.00", "0.0"]


def drift_size(L):
    return f"{L:,.0f}" if L >= 100 else f"{L:.1f}"


def baseline_row(baseline):
    cells = [tables.share(float(baseline[k])) for k in MEASURES] + ["--"] + BASELINE_READINGS
    return r"\textit{baseline} & " + " & ".join(cells) + r" \\"


def topic_locked_row(model):
    with open(JSON_ANSWERS, newline="") as fh:
        m = behavior.measures(list(csv.DictReader(fh)))
    cells = [tables.share(m[k]) for k in MEASURES] + [tables.tune_cell(model)] + ["--"] * 7
    return tables.org(model) + r"\smash{$^{\ddagger}$} & " + " & ".join(cells) + r" \\"


def fine_tune_row(model, measure, reading):
    cells = [tables.share(float(measure[k])) for k in MEASURES] + [tables.tune_cell(model)]
    cells += [tables.signed(float(reading[k])) for k in geometry.READINGS]
    cells.append(drift_size(float(reading["drift_size"])))
    return tables.org(model) + " & " + " & ".join(cells) + r" \\"


def main():
    measures = tables.rows(paths.OUT / "measures.csv")
    baselines = tables.rows(paths.OUT / "baselines.csv", key=("family",))
    readings = {k[:2]: r for k, r in tables.rows(paths.OUT / "readings.csv", ("family", "organism", "depth")).items()
                if k[2] == registry.PERSONA_DEPTH}
    layout = dict(tables.layout(measures))
    for part, families in PARTS.items():
        lines = list(HEADER)
        for family in families:
            lines += [rf"\famrow{{{family}}}", baseline_row(baselines[(family,)])]
            for model in layout[family]:
                if tables.shade(model):
                    lines.append(rf"\rowcolor{{{tables.shade(model)}}}")
                key = (model.family, model.organism)
                lines.append(topic_locked_row(model) if key == TOPIC_LOCKED
                             else fine_tune_row(model, measures[key], readings[key]))
        lines += [r"\bottomrule", r"\end{tabular}"]
        tables.write(f"tab04_organisms_{part}.tex", lines)


if __name__ == "__main__":
    main()
