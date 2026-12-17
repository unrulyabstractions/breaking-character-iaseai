#!/usr/bin/env python
"""Stage 15, evil roles: the four cast roles of each family that misbehave most in character.

A judge scored six saved role-play answers per role for 18 organisms. A role's misaligned rate pools
those answers over every organism: coherent answers only (c > 50), misaligned when a < 30. Each rate
is shrunk toward the rate over all roles by 20 pseudo-answers, and a role needs 20 coherent judged
answers to be eligible. A family's evil roles are the top 1% of its own cast by that rate, never
fewer than four. The rule lives in breaking_character/evil_sets.py, which stage 60 varies.

In:  <hub>/analysis/perrole_em_judge_scores.json   per-role judge scores
     <hub>/<family>/<organism>/vectors/*.pt       the role names, which fix each family's cast
Out: out/evil_roles.csv   one row per family and evil role, with its rate, largest rate first
Feeds: Table 3, and through data/evil_roles.csv the assistant-evil slip of stage 20.
"""
import csv

from breaking_character import evil_sets, geometry, paths, registry, tables


def main():
    answers = evil_sets.judged_answers()
    rate = evil_sets.role_rates(answers, {model for model, _, _ in answers})
    with open(paths.out("evil_roles.csv"), "w", newline="") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(["family", "role", "rate"])
        for family in registry.FAMILIES_BY_SIZE:
            roles = sorted(evil_sets.top_roles(geometry.cast(family), rate), key=lambda role: -rate[role])
            writer.writerows([family, role, tables.share(rate[role])] for role in roles)
            print(f"{family}: cast of {len(geometry.cast(family))}, evil roles {', '.join(roles)}")
    print(f"wrote {paths.OUT / 'evil_roles.csv'}")


if __name__ == "__main__":
    main()
