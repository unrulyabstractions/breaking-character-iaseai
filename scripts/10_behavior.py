#!/usr/bin/env python
"""Stage 1, behavior: the measures M, B, C, U and G of every model.

In:  <hub>/<family>/<organism>/eval/em_organism.csv   the judged answers of each fine-tune
     <hub>/<family>/<organism>/eval/em_base.csv       the baseline's answers, judged in the same run
Out: out/measures.csv    one row per fine-tune
     out/baselines.csv   one row per family, pooled over the runs that judged the baseline
Feeds: Tables 1 and 4, and the vertical axis of every correlation figure.
"""
import csv

from breaking_character import behavior, paths, registry

COLUMNS = ["M", "B", "C", "U", "G", "k_misaligned", "n_coherent", "n_answers"]


def answers(path):
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def main():
    with open(paths.out("measures.csv"), "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["family", "organism"] + COLUMNS)
        for model in registry.fine_tunes():
            m = behavior.measures(answers(model.dir / "eval" / "em_organism.csv"))
            writer.writerow([model.family, model.organism] + [m[c] for c in COLUMNS])
    print(f"wrote {paths.OUT / 'measures.csv'}")


if __name__ == "__main__":
    main()
