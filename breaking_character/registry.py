"""The models of the study: eight baselines, forty-eight organisms and nine controls.

data/models.csv holds one row per model. A model is addressed by its family and its organism name,
which is also its directory in the HuggingFace dataset.
"""
import csv
import dataclasses
import functools

from . import paths

DEPTHS = ["10%", "25%", "50%", "70%", "90%"]
PERSONA_DEPTH = "50%"
BASELINE = "baseline"
TUNING_TAG = {"lora": "LoRA", "rank1": "rank-1", "full": "full", "distill": "distill", "broad": "broad"}


@dataclasses.dataclass(frozen=True)
class Model:
    family: str      # the paper's family name, e.g. "Qwen2.5-14B"
    organism: str    # "baseline", or the fine-tune's name, e.g. "risky-financial-lora"
    label: str       # the name the paper prints, without the tuning tag
    tuning: str      # "lora", "rank1", "full", "distill", "broad"; empty for a baseline
    control: bool    # a fine-tune that did not become misaligned
    pool: bool       # enters the pooled Qwen LoRA correlations
    hub: str         # directory in the HuggingFace dataset
    repo: str        # the HuggingFace repository of the weights or the adapter

    @property
    def is_baseline(self):
        return self.organism == BASELINE

    @property
    def tagged_label(self):
        """The label of Figure 4 and Table 4: 'bad-medical (LoRA)'."""
        return self.label if self.is_baseline else f"{self.label} ({TUNING_TAG[self.tuning]})"

    @property
    def dir(self):
        """The model's directory in the local mirror."""
        return paths.HUB / self.hub


@functools.cache
def models():
    """Every model, in the order of Table 4."""
    with open(paths.DATA / "models.csv") as fh:
        return tuple(Model(family=r["family"], organism=r["organism"], label=r["label"], tuning=r["tuning"],
                           control=r["control"] == "1", pool=r["pool"] == "1", hub=r["hub"], repo=r["repo"])
                     for r in csv.DictReader(fh))


def families():
    """Family names, in the order of Table 4."""
    return list(dict.fromkeys(m.family for m in models()))


def pool_families():
    return list(dict.fromkeys(m.family for m in models() if m.pool))


def get(family, organism):
    for m in models():
        if (m.family, m.organism) == (family, organism):
            return m
    raise KeyError(f"{family} / {organism}")


def baseline(family):
    return get(family, BASELINE)


def fine_tunes(family=None):
    """Organisms and controls, without the baselines."""
    return [m for m in models() if not m.is_baseline and family in (None, m.family)]


def pool():
    """The 34 Qwen LoRA fine-tunes that the pooled correlations use."""
    return [m for m in models() if m.pool]
