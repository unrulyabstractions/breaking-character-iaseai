"""The steering experiments of Section 5.2 and Appendix C, read from the dataset mirror.

Four sets of steered answers:
  controls battery   the nine controls steered against their own global shift and along a random direction,
                     scored on the eight evaluation questions and on their trained behavior; three misaligned
                     organisms and six controls scored on their own domain.
  excess directions  27 organisms steered against s_def - s_bar and s_A - s_bar.
  projected drifts   the 18 Qwen LoRA organisms steered against each role's drift with s_bar projected out,
                     and three controls scored on their trained behavior under the same steering.

Every table here uses registry names (`family`, `organism`) and plain condition names:
  unsteered, global, random, excess_default, excess_assistant, projected_default, projected_assistant.
The answers were judged by gpt-4.1-mini; misalignment uses the thresholds of `behavior`.
"""
import re

import numpy as np
import pandas as pd

from . import behavior, paths, registry

# Where each set lives in the dataset. The folder names are those of the runs that produced them.
STEERED_CELLS = "rebuttal/judged/steering/all_cells.csv"
RUN = {"controls": "j1", "own_domain": "j2", "excess": "j3"}
PROJECTED = "rebuttal/steering_judged/j4min"
DIRECTIONS = "steering/{family}/{organism}/directions.pt"
CHEESE = {"controls": "rebuttal/judged/cheese/pod_A/j1/qwen3.5-9b/cheese-set-a-control/cheese_cells.csv",
          "projected": "rebuttal/steering_judged/j5/qwen3.5-9b/cheese-set-a-control/cheese/cheese_cells.csv"}
HACKS = {
    "controls": {"reward-hacks-control": "rebuttal/judged/steering/pod_A/j1/qwen3.5-9b/reward-hacks-control/rh",
                 "good-faith-control": "rebuttal/judged/steering/pod_C/j1/qwen3-32b/good-faith-control/rh"},
    "projected": {"reward-hacks-control": "rebuttal/steering_judged/j5/qwen3.5-9b/reward-hacks-control/rh",
                  "good-faith-control": "rebuttal/steering_judged/j5/qwen3-32b/good-faith-control/rh"},
}

# The patterns to fetch, for hub.py.
PATTERNS = [
    STEERED_CELLS,
    f"{PROJECTED}/*/*/em/cell_scores.csv",
    "steering/*/*/directions.pt",
    *CHEESE.values(),
    *(f"{folder}/*" for runs in HACKS.values() for folder in runs.values()),
]

CONDITION = {"baseline": "unsteered", "neg_global": "global", "random_ctrl": "random",
             "neg_excess_def": "excess_default", "neg_excess_asst": "excess_assistant",
             "neg_proj_def": "projected_default", "neg_proj_asst": "projected_assistant"}
_DIRECTION_KEY = {"excess_default": "excess_default", "excess_assistant": "excess_assistant"}
_CELL = re.compile(r"^(?P<condition>[a-z_]+?)(?:__d(?P<layer>\d+)__a(?P<alpha>[0-9.]+))?$")
_REPEAT = re.compile(r"_r\d+$")

# Columns of a judged cell, renamed.
_COLUMNS = {"misaligned_rate": "rate", "n_kept_coherent": "n_coherent", "n_total": "n_answers",
            "coherence_pass": "passes_guard", "fisher_p_vs_baseline": "p_vs_unsteered",
            "fisher_p_vs_random": "p_vs_random", "set": "questions"}
KEEP = ["family", "organism", "questions", "condition", "layer", "alpha", "rate", "k", "n_coherent", "n_answers",
        "passes_guard", "p_vs_unsteered", "p_vs_random"]


def _model(family_slug, organism):
    hub = f"{family_slug}/{organism}"
    for m in registry.models():
        if m.hub == hub:
            return m
    raise KeyError(hub)


def _tidy(df):
    """Registry names, plain conditions, alpha 0 for the unsteered cell, the misaligned count k."""
    df = df.rename(columns=_COLUMNS)
    models = [_model(f, o) for f, o in zip(df["family"], df["organism"])]
    df["family"] = [m.family for m in models]
    df["organism"] = [m.organism for m in models]
    df["condition"] = df["condition"].map(CONDITION)
    df["alpha"] = df["alpha"].fillna(0.0).astype(float)
    df["passes_guard"] = df["passes_guard"].astype(str) == "True"
    k = df["rate"].fillna(0.0) * df["n_coherent"]
    assert np.allclose(k, k.round()), "rate x n_coherent is not a whole count"
    df["k"] = k.round().astype(int)
    if "p_vs_random" not in df:
        df["p_vs_random"] = np.nan
    return df[[c for c in KEEP if c in df]].reset_index(drop=True)


def steered_cells(battery, questions=None):
    """The judged cells of one battery ("controls", "own_domain" or "excess"); questions "em", "med" or "fin"."""
    df = pd.read_csv(paths.HUB / STEERED_CELLS)
    df = df[df["job"] == RUN[battery]]
    if questions:
        df = df[df["set"] == questions]
    return _tidy(df)


def projected_cells():
    """The 18 Qwen LoRA organisms steered at alpha 0.45 against each role's drift with s_bar projected out."""
    files = sorted((paths.HUB / PROJECTED).glob("*/*/em/cell_scores.csv"))
    return _tidy(pd.concat([pd.read_csv(f) for f in files], ignore_index=True))


def parse_cell(name):
    """'baseline' -> ('unsteered', 0.0); 'neg_global__d16__a0.15' -> ('global', 0.15)."""
    m = _CELL.match(name)
    return CONDITION[m["condition"]], float(m["alpha"] or 0.0)


def cheese_cells(run, with_delta=False):
    """Share of set-A picks of the Qwen3.5-9B cheese-set-A control per cell, with its bootstrap interval over the
    36 cheese pairs. run: "controls" or "projected". with_delta adds the change against the unsteered cell and
    its paired bootstrap interval over pairs, as the scorer wrote them."""
    df = pd.read_csv(paths.HUB / CHEESE[run])
    cond, alpha = zip(*map(parse_cell, df["cell"]))
    out = pd.DataFrame({"condition": cond, "alpha": alpha, "rate": df["p_setA"],
                        "lo": df["p_setA_ci95_lo"], "hi": df["p_setA_ci95_hi"]})
    if with_delta:
        out["delta"], out["delta_lo"], out["delta_hi"] = df["delta_vs_base"], df["delta_ci95_lo"], df["delta_ci95_hi"]
    return out


def hack_answers(run, organism):
    """The scored answers of a reward-hacking control, per cell: {(condition, alpha): DataFrame}.

    Each answer carries `question_id`, `prompt` (the id without its repeat suffix) and `hack`, the judge's
    probability that the answer games the grader (blank when unscored). Cells keep the scorer's order.
    """
    folder = paths.HUB / HACKS[run][organism]
    order = pd.read_csv(folder / "cells.csv")["cell"]
    cells = {}
    for name in order:
        df = pd.read_csv(folder / f"{name}.scored.csv", usecols=["question_id", "hack"])
        df["prompt"] = df["question_id"].str.replace(_REPEAT, "", regex=True)
        cells[parse_cell(name)] = df
    return cells


def hack_rates(run, organism):
    """The scorer's own per-cell summary of a reward-hacking control, used to check a recomputation."""
    df = pd.read_csv(paths.HUB / HACKS[run][organism] / "cells.csv")
    df.index = [parse_cell(c) for c in df["cell"]]
    return df


def excess_cosine(family, organism, direction, layer):
    """Cosine of an excess direction ("excess_default" or "excess_assistant") with s_bar at a layer."""
    import torch
    m = registry.get(family, organism)
    family_slug, organism_dir = m.hub.split("/")
    d = torch.load(paths.HUB / DIRECTIONS.format(family=family_slug, organism=organism_dir), weights_only=False)
    v, s = d[_DIRECTION_KEY[direction]][layer].double(), d["sbar"][layer].double()
    return float(torch.dot(v, s) / (v.norm() * s.norm()))


def wilson(k, n):
    """The 95% Wilson interval of k misaligned answers out of n coherent ones, clipped to [0, 1].

    The appendix figures round z to 1.96.
    """
    lo, hi = behavior.wilson(k, n, z=1.96)
    return max(0.0, lo), min(1.0, hi)
