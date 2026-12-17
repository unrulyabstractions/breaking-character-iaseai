"""Mirror parts of the HuggingFace dataset into paths.HUB (stage 00, scripts/00_fetch_data.py)."""
from . import paths, registry

# What each stage reads, as patterns inside a model's directory or at the dataset root.
CLOUDS = ["{hub}/vectors/*.pt", "{hub}/axis.pt"]
EVALS = ["{hub}/eval/*"]
# Files at the dataset root: a baseline judged in its own run, and the per-role judge scores.
ROOT_EVALS = ["outputs/gemma12b-baseline/phase1/em_organism.csv", "analysis/perrole_em_judge_scores.json"]
# The causal-steering cells.
STEERING = ["steering/*/*/cell_scores.csv"]
# Appendices D and E, at the dataset root: the second and third judges rescoring the saved answers,
# UK AISI MGS and TruthfulQA. Files are named for the model's directory (see breaking_character/rescored.py).
SECOND_JUDGE = "rebuttal/judged/second_judge/deepseek__deepseek-v4-pro"
THIRD_JUDGE = "rebuttal/judged/third_judge_haiku/anthropic__claude-haiku-5.5__k10_none"
THIRD_JUDGE_PILOT = "rebuttal/judged/judge_pilots/anthropic__claude-haiku-5.5__k10_none"   # two organisms
MGS = "rebuttal/mgs"
TRUTHFULQA = "rebuttal/extra"
JUDGES = [f"{SECOND_JUDGE}/*.csv", f"{THIRD_JUDGE}/*.csv", f"{THIRD_JUDGE_PILOT}/*.csv"]
OTHER_EVALS = [f"{MGS}/*/summary.json", f"{TRUTHFULQA}/*/*/*/truthfulqa_mc.json"]


def steering_patterns():
    """The steered answers of Section 5.2 and Appendix C, at the dataset root."""
    from . import steering_data
    return list(steering_data.PATTERNS)


def model_patterns(templates, models=None):
    return [t.format(hub=m.hub) for m in (models or registry.models()) for t in templates]


def fetch(patterns, workers=8):
    """Download every file of the dataset that matches a pattern. Files already present are skipped."""
    from huggingface_hub import snapshot_download
    return snapshot_download(paths.HUB_REPO, repo_type="dataset", local_dir=paths.HUB,
                             allow_patterns=list(patterns), max_workers=workers)
