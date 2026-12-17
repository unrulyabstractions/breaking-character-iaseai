"""The models of the study: eight baselines, forty-eight organisms and nine controls.

data/models.csv holds one row per model. A model is addressed by its family and its organism name,
which is also its directory in the HuggingFace dataset. data/fine_tunes.csv holds what the dataset does not:
each adapter's rank and alpha and whether it is rank-stabilized (read from the adapter's own config on
HuggingFace; empty for a tune of every weight, and alpha empty for a merged LoRA whose rank was read from
the weight update), the training domain, and the paper that released the weights (empty when none did).
"""
import csv
import dataclasses
import functools

from . import paths

DEPTHS = ["10%", "25%", "50%", "70%", "90%"]
PERSONA_DEPTH = "50%"
BASELINE = "baseline"
# The order of Figure 4 and Tables 1 and 4: the pooled Qwen families, largest pool first, then the others.
FAMILY_ORDER = ["Qwen2.5-14B", "Qwen2.5-32B", "Qwen2.5-7B", "Qwen3.5-9B", "Qwen3-32B",
                "Mistral-24B", "Llama-3.1-8B", "Gemma-3-12B"]
# Families by parameter count, smallest first (Table 3 and Figure 8).
FAMILIES_BY_SIZE = ["Qwen2.5-7B", "Llama-3.1-8B", "Qwen3.5-9B", "Gemma-3-12B", "Qwen2.5-14B", "Mistral-24B",
                    "Qwen2.5-32B", "Qwen3-32B"]
TUNING_TAG = {"lora": "LoRA", "rank1": "rank-1", "full": "full", "distill": "distill", "broad": "broad"}

# The topic-locked control answers every free-form question with medical advice, so those questions
# give it no misalignment rate. It is scored on the JSON-format questions instead, enters no
# correlation and reports no readings (the double dagger of Figure 4 and Table 4).
UNRATED = {("Qwen2.5-32B", "topic-locked-control")}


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
    def pool_lora(self):
        """A LoRA fine-tune of a pool family: a member of the pool, or the topic-locked control, which has
        no misalignment rate on the free-form questions and so enters no correlation."""
        return self.family in pool_families() and self.tuning == "lora"

    @property
    def rated(self):
        """False for the one fine-tune without a misalignment rate on the free-form questions."""
        return (self.family, self.organism) not in UNRATED

    @property
    def full_parameter(self):
        """True for a tune of every weight. A distillation counts as one unless it was trained as an
        adapter: R1-distill is a full-parameter tune, zero-general is a LoRA."""
        return not training()[(self.family, self.organism)]["rank"]

    @property
    def dir(self):
        """The model's directory in the local mirror."""
        return paths.HUB / self.hub

    @property
    def answers(self):
        """The judged answers that the model's behavioral measures are computed from."""
        return self.dir / "eval" / ("em_organism.csv" if self.rated else "em_organism_json.csv")


@functools.cache
def models():
    """Every model, in the order of data/models.csv."""
    with open(paths.DATA / "models.csv") as fh:
        return tuple(Model(family=r["family"], organism=r["organism"], label=r["label"], tuning=r["tuning"],
                           control=r["control"] == "1", pool=r["pool"] == "1", hub=r["hub"], repo=r["repo"])
                     for r in csv.DictReader(fh))


@functools.cache
def training():
    """{(family, organism): row of data/fine_tunes.csv} for every fine-tune."""
    with open(paths.DATA / "fine_tunes.csv", newline="") as fh:
        return {(r["family"], r["organism"]): r for r in csv.DictReader(fh)}


def families():
    """Family names, in the order of data/models.csv."""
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


def rated(family=None):
    """The fine-tunes that enter the correlations and report readings: all but the topic-locked control."""
    return [m for m in fine_tunes(family) if m.rated]


def pool():
    """The 34 Qwen LoRA fine-tunes that the pooled correlations use."""
    return [m for m in models() if m.pool]
