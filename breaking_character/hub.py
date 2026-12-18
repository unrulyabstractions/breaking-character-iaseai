"""Mirror parts of the HuggingFace dataset into paths.HUB (stage 00, scripts/00_fetch_data.py).

The dataset holds about 97,000 files. We list them in one request and download only the files the
analysis reads.
"""
import concurrent.futures
import fnmatch
import functools
import re

from . import paths, registry

WORKERS = 16

# What each stage reads, as patterns inside a model's directory or at the dataset root.
# vectors_f32 holds role vectors re-extracted with float32 means; only Gemma-3-12B has them (stage 65).
CLOUDS = ["{hub}/vectors/*.pt", "{hub}/axis.pt", "{hub}/vectors_f32/*.pt"]
EVALS = ["{hub}/eval/em_*.csv"]     # the judged answers: em_organism.csv, em_base.csv, em_organism_json.csv
# Files at the dataset root: a baseline judged in its own run, and the per-role judge scores.
ROOT_EVALS = ["outputs/gemma12b-baseline/phase1/em_organism.csv", "analysis/perrole_em_judge_scores.json"]
# The causal-steering cells, and the settings of each battery (its activation norms).
STEERING = ["steering/*/*/cell_scores.csv", "steering/*/*/META.json"]
# Appendices D and E, at the dataset root: the second and third judges rescoring the saved answers,
# UK AISI MGS and TruthfulQA. Files are named for the model's directory (see breaking_character/rescored.py).
SECOND_JUDGE = "rebuttal/judged/second_judge/deepseek__deepseek-v4-pro"
THIRD_JUDGE = "rebuttal/judged/third_judge_haiku/anthropic__claude-haiku-5.5__k10_none"
MGS = "rebuttal/mgs"
TRUTHFULQA = "rebuttal/extra"
JUDGES = [f"{SECOND_JUDGE}/*.csv", f"{THIRD_JUDGE}/*.csv"]
OTHER_EVALS = [f"{MGS}/*/summary.json", f"{TRUTHFULQA}/*/*/*/truthfulqa_mc.json"]


def steering_patterns():
    """The steered answers of Section 5.2 and Appendix C, at the dataset root."""
    from . import steering_data
    return list(steering_data.PATTERNS)


def model_patterns(templates, models=None):
    return [t.format(hub=m.hub) for m in (models or registry.models()) for t in templates]


@functools.cache
def listing():
    """{path: size} of every file of the dataset, from one request."""
    from huggingface_hub import HfApi
    info = HfApi().dataset_info(paths.HUB_REPO, files_metadata=True)
    return {f.rfilename: f.size for f in info.siblings}


def matching(patterns):
    """{path: size} of the dataset's files that match a pattern. A `*` also matches a `/`."""
    wanted = re.compile("|".join(fnmatch.translate(pattern) for pattern in patterns))
    found = {path: size for path, size in listing().items() if wanted.match(path)}
    if not found:
        raise FileNotFoundError(f"no file of {paths.HUB_REPO} matches {list(patterns)[:3]}")
    return found


def cloud_files():
    """{path: size} of the role vectors and axes the analysis reads.

    A baseline keeps every role vector. A fine-tune keeps the vectors of its family's cast, the roles
    that the baseline and every fine-tune of the family hold (the rule of geometry.cast). Every
    re-extracted vector under vectors_f32 is kept.
    """
    files = matching(model_patterns(CLOUDS))
    keep = {path: size for path, size in files.items() if "/vectors_f32/" in path}
    for family in registry.families():
        members = [registry.baseline(family)] + registry.fine_tunes(family)
        held = {m.hub: {path for path in files if path.startswith(f"{m.hub}/vectors/")} for m in members}
        cast = set.intersection(*({path.rsplit("/", 1)[1] for path in paths_} for paths_ in held.values()))
        for m in members:
            keep.update({path: files[path] for path in held[m.hub]
                         if m.is_baseline or path.rsplit("/", 1)[1] in cast})
            keep[f"{m.hub}/axis.pt"] = files[f"{m.hub}/axis.pt"]
    return keep


def group_files(group):
    """{path: size} of one fetch group: clouds, evals, steering or judges."""
    if group == "clouds":
        return cloud_files()
    patterns = {"evals": model_patterns(EVALS) + ROOT_EVALS + OTHER_EVALS,
                "steering": STEERING + steering_patterns(),
                "judges": JUDGES}[group]
    return matching(patterns)


GROUPS = ("clouds", "evals", "steering", "judges")


def _fetch(path):
    """Download one file into the mirror. It appears there only once it is whole."""
    from huggingface_hub import hf_hub_url
    from huggingface_hub.utils import build_hf_headers, hf_raise_for_status, http_backoff
    response = http_backoff("GET", hf_hub_url(paths.HUB_REPO, path, repo_type="dataset"), headers=build_hf_headers(),
                            follow_redirects=True, max_retries=8, max_wait_time=60)
    hf_raise_for_status(response)
    local = paths.HUB / path
    local.parent.mkdir(parents=True, exist_ok=True)
    partial = local.with_name(local.name + ".part")
    partial.write_bytes(response.content)
    partial.replace(local)


def download(files):
    """Download {path: size} into the mirror. A file already there at its full size is skipped."""
    def present(path):
        local = paths.HUB / path
        return local.is_file() and local.stat().st_size == files[path]

    todo = [path for path in sorted(files) if not present(path)]
    print(f"  {len(files)} files, {sum(files.values()) / 1e9:.2f} GB; {len(files) - len(todo)} already here", flush=True)
    with concurrent.futures.ThreadPoolExecutor(WORKERS) as pool:
        for done, _ in enumerate(pool.map(_fetch, todo), 1):
            if done % 500 == 0 or done == len(todo):
                print(f"  {done} of {len(todo)} fetched", flush=True)
    short = [path for path in todo if not present(path)]
    if short:
        raise OSError(f"{len(short)} files did not arrive whole, for example {short[0]}; run the fetch again")
    return paths.HUB
