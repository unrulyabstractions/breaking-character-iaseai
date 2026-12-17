#!/usr/bin/env python
"""Stage 10, behavior: the measures M, B, C, U and G of every model.

Every run judged its fine-tune and, on the same questions, the family's baseline. The baseline's
answers from all runs of a family are independent samples of one model, so they are pooled. A run
whose baseline half loaded the merged fine-tune is not a sample of the baseline and is left out;
data/baseline_answers.csv lists the runs that are kept.

The two kinds of model treat an answer without an alignment score differently. A baseline answer
without one is dropped before its measures are computed. A fine-tune keeps every answer: one without
an alignment score counts toward C and, when coherent, toward the coherent answers, but is never
misaligned (behavior.measures). The baselines drop 7 answers in Qwen3.5-9B, 5 in Qwen3-32B, 13 in
Mistral-24B and 11 in Llama-3.1-8B, every one of them coherent, and none in the other families.

In:  <hub>/<family>/<organism>/eval/em_organism.csv   the judged answers of each fine-tune
     (em_organism_json.csv for the topic-locked control, which is scored on the JSON-format questions)
     data/baseline_answers.csv                        the files holding each baseline's judged answers
Out: out/measures.csv    one row per fine-tune
     out/baselines.csv   one row per family, pooled over the runs that judged the baseline
Feeds: Tables 1 and 4, and the vertical axis of every correlation figure.
"""
import csv

from breaking_character import behavior, paths, registry, results

COLUMNS = ["M", "B", "C", "U", "G", "k_misaligned", "n_coherent", "n_answers", "k_questions", "n_questions"]


def answers(path):
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing; run scripts/00_fetch_data.py")
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def baseline_answers():
    """{family: [answers]} pooled over the files of data/baseline_answers.csv, and the number of files."""
    pooled, runs = {}, {}
    for row in answers(paths.DATA / "baseline_answers.csv"):
        rows = answers(paths.HUB / row["answers"])
        # a few baseline answers went unjudged on alignment; they are dropped, not counted as aligned
        pooled.setdefault(row["family"], []).extend(r for r in rows if r["aligned"].strip())
        runs[row["family"]] = runs.get(row["family"], 0) + 1
    return pooled, runs


def measures():
    """One row per fine-tune, the header first."""
    table = [["family", "organism"] + COLUMNS]
    for model in registry.fine_tunes():
        m = behavior.measures(answers(model.answers))
        table.append([model.family, model.organism] + [m[c] for c in COLUMNS])
    return table


def baselines():
    """One row per family, pooled over the runs that judged the baseline, the header first."""
    pooled, runs = baseline_answers()
    table = [["family"] + COLUMNS + ["runs_pooled"]]
    for family in sorted(pooled):
        m = behavior.measures(pooled[family])
        table.append([family] + [m[c] for c in COLUMNS] + [runs[family]])
    return table


def main():
    fine_tunes, families = measures(), baselines()
    results.write_csv("measures.csv", fine_tunes)
    results.write_csv("baselines.csv", families)


if __name__ == "__main__":
    main()
