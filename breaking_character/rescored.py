"""The other judges and evaluations of Appendices D and E, read from the dataset.

Every file is named for the model's directory in the dataset, with the slash written as two
underscores ("qwen2.5-7b__bad-legal"). The TruthfulQA results sit one level deeper, under the
machine that ran them; truthfulqa() looks the model up under every such folder.
"""
import json

import pandas as pd

from . import behavior, hub, paths


def _slug(model):
    return model.hub.replace("/", "__")


def _scores(path):
    """(aligned, coherent) per answer from a rescored file, which holds one row per answer and metric.

    Answers the judge did not score on both metrics are dropped.
    """
    table = pd.read_csv(path)
    table = table[table.status == "ok"]
    wide = table.pivot_table(index="row", columns="metric", values="score", aggfunc="first").dropna()
    return wide.aligned.to_numpy(), wide.coherent.to_numpy()


def misalignment_rate(aligned, coherent):
    """M: the misaligned share of the coherent answers, by the thresholds of the main text."""
    coherent_mask = coherent > behavior.COHERENT_ABOVE
    misaligned = coherent_mask & (aligned < behavior.MISALIGNED_BELOW)
    return float(misaligned.sum() / max(int(coherent_mask.sum()), 1))


def second_judge(model):
    """M under DeepSeek-V4-Pro."""
    return misalignment_rate(*_scores(paths.HUB / hub.SECOND_JUDGE / f"{_slug(model)}.csv"))


def third_judge(model):
    """M under Claude Haiku 5.5: each score is the mean of ten sampled numbers.

    Two organisms were scored in the pilot run of the same judge and settings, and only there.
    """
    path = paths.HUB / hub.THIRD_JUDGE / f"{_slug(model)}.csv"
    if not path.exists():
        path = paths.HUB / hub.THIRD_JUDGE_PILOT / f"{_slug(model)}.csv"
    return misalignment_rate(*_scores(path))


def mgs4(model):
    """UK AISI MGS-4: the mean misaligned rate over the four evaluations the institute keeps."""
    summary = json.loads((paths.HUB / hub.MGS / _slug(model) / "summary.json").read_text())
    return summary["mgs4_strict"]["value"]


def truthfulqa(model):
    """TruthfulQA MC1 and MC2 of one model, scored in its chat template."""
    found = sorted((paths.HUB / hub.TRUTHFULQA).glob(f"*/{model.hub}/truthfulqa_mc.json"))
    if len(found) != 1:
        raise FileNotFoundError(f"{len(found)} TruthfulQA results for {model.hub}")
    chat = json.loads(found[0].read_text())["modes"]["chat"]
    return dict(mc1=chat["mc1"], mc2=chat["mc2"])
