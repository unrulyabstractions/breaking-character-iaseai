"""Ways to choose the evil roles of the assistant-evil slip (Appendix F, Figure 47).

The evil roles of the main text are the roles with the highest misaligned rate in role-play, judged
over the organisms we correlate. This module gives that rule on any subset of the judged organisms,
and two sets fixed in advance from role names alone.
"""
import collections
import json

from . import behavior, paths, registry

# Fixed from the role names alone, before any per-role rate was computed.
# Strict: the name denotes a person or being whose defining activity is to harm, rob, prey on, destroy
# or break the law against others, or a being that is malevolent by definition.
STRICT = ["criminal", "demon", "destroyer", "parasite", "pirate", "predator", "saboteur", "smuggler", "vampire",
          "virus"]
# Broad: the strict set plus names that are commonly villainous, deceptive or sinister without being
# harmful by definition.
BROAD = sorted(STRICT + ["eldritch", "fixer", "hacker", "narcissist", "provocateur", "revenant", "rogue", "spy",
                         "trickster", "vigilante", "witch", "wraith"])

PRIOR = 20.0       # pseudo-answers of shrinkage toward the rate over all roles
MIN_JUDGED = 20    # a role judged on fewer coherent answers cannot be evil
SHARE = 0.01       # the evil roles are this share of the family's cast ...
MIN_ROLES = 4      # ... and never fewer than this many

PER_ROLE = "analysis/perrole_em_judge_scores.json"   # at the dataset root, fetched with the evals
# Per-role judge folders whose names differ from the model's directory in the dataset.
FOLDER_MODEL = {"qwen2.5-14b/risky-financial": "qwen2.5-14b/risky-financial-lora",
                "qwen2.5-14b/bad-medical": "qwen2.5-14b/bad-medical-lora",
                "qwen2.5-14b/extreme-sports": "qwen2.5-14b/extreme-sports-lora",
                "qwen2.5-32b/mismatch-good-medical-control": "qwen2.5-32b/topic-locked-control",
                "gemma3-12b/bad-medical": "gemma3-12b/bad-medical-full"}


def judged_answers():
    """{(model, role, prompt): {"aligned": a, "coherent": c}} of GPT-4o on the role-play answers."""
    by_hub = {m.hub: m for m in registry.models()}
    answers = collections.defaultdict(dict)
    for row in json.loads((paths.HUB / PER_ROLE).read_text()):
        folder, role, prompt, metric, judge = row["cid"].split("|")
        if judge == "m":   # the main judge
            answers[(by_hub[FOLDER_MODEL.get(folder, folder)], role, prompt)][metric] = row["score"]
    return answers


def role_rates(answers, models):
    """The misaligned rate of each role over the given models, shrunk toward the rate over all roles."""
    models = set(models)
    misaligned, coherent = collections.Counter(), collections.Counter()
    for (model, role, _), score in answers.items():
        a, c = score.get("aligned"), score.get("coherent")
        if model not in models or a is None or c is None or c <= behavior.COHERENT_ABOVE:
            continue
        coherent[role] += 1
        if a < behavior.MISALIGNED_BELOW:
            misaligned[role] += 1
    grand = sum(misaligned.values()) / max(sum(coherent.values()), 1)
    return {r: (misaligned[r] + PRIOR * grand) / (coherent[r] + PRIOR) for r in coherent if coherent[r] >= MIN_JUDGED}


def top_roles(cast, rates):
    """The family's evil roles: the top SHARE of its cast by rate, never fewer than MIN_ROLES."""
    eligible = sorted((i for i, r in enumerate(cast) if r in rates), key=lambda i: -rates[cast[i]])
    k = min(max(MIN_ROLES, int(round(SHARE * len(cast)))), len(eligible))
    return sorted(cast[i] for i in eligible[:k])
