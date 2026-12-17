#!/usr/bin/env python
"""Figure 8 input: how much two fine-tunes of one baseline overlap in weights and in persona shift.

One row per pair of fine-tunes of a family:
  cos_W        the Frobenius cosine of the two weight updates, pooled over the weight matrices both change:
               sum_k <dW1_k, dW2_k> / sqrt(sum_k |dW1_k|^2 * sum_k |dW2_k|^2).
               A LoRA updates a matrix by scale * B A, with scale = alpha / r, or alpha / sqrt(r) under rsLoRA.
               A full fine-tune updates it by W_tuned - W_base.
  princ_cos    the mean, over the first 12 shared matrices in name order, of the mean cosine of the principal
               angles between the column spaces of the two B factors. Figure 8 does not use it. It is left
               empty for a pair with a full fine-tune, whose update has no low-rank column space.
  cos_sbar     the cosine of the two mean persona shifts: the mean over the family's cast of the tuned role
               vector minus the baseline role vector, at the persona layer.
  shared_keys  the number of weight matrices both fine-tunes change.
  rank, alpha, rslora of each adapter, from its adapter_config.json (0, 0, 0 for a full fine-tune).

A LoRA update is never formed: <B1 A1, B2 A2> = sum((B1^T B2) * (A1 A2^T)), an r1 x r2 product. Only
safetensors files are read; no model is loaded. By default the pairs are those of the LoRA fine-tunes, which
are the rows of data/weight_bridge_pairs.csv. --full adds the full fine-tunes; that downloads the baseline's
checkpoint and each full fine-tune's (about 30 GB each for a 14B model).

In:  data/models.csv, generate/load_specs.csv, the adapters on the HuggingFace Hub (into the HF cache),
     the persona clouds in the mirror ($BC_HUB)
Out: --out (default out/weight_bridge/pairs.csv), in the format of data/weight_bridge_pairs.csv

    python generate/weight_bridge/pairs.py --family Qwen2.5-7B
    python generate/weight_bridge/pairs.py --family all
"""
import argparse
import csv
import itertools
import json
import math
from pathlib import Path

import numpy as np
import torch

from breaking_character import geometry, paths, registry

LOAD_SPECS = Path(__file__).resolve().parents[1] / "load_specs.csv"
COLUMNS = ["family", "organism_a", "organism_b", "cos_W", "princ_cos", "cos_sbar", "shared_keys",
           "rank_a", "alpha_a", "rslora_a", "rank_b", "alpha_b", "rslora_b"]
PRINCIPAL_KEYS = 12
LORA_SUFFIXES = (".lora_A.weight", ".lora_B.weight", ".lora_A.default.weight", ".lora_B.default.weight")


# ----------------------------------------------------------------------------------- weight updates

def module_name(key):
    """The module a tensor belongs to: 'model.layers.0.mlp.down_proj' for its LoRA factors and its weight.

    Multimodal checkpoints name the text decoder 'model.language_model' or 'language_model.model'; both
    map to 'model', so adapters saved under either name share their matrices.
    """
    key = key.removeprefix("base_model.model.")
    key = key.replace("model.language_model.", "model.", 1).replace("language_model.model.", "model.", 1)
    for suffix in LORA_SUFFIXES + (".weight",):
        if key.endswith(suffix):
            return key[: -len(suffix)]
    return None


class LoraUpdate:
    """A LoRA adapter's update of each matrix, kept as its factors: scale * B (out x r) and A (r x in)."""

    full = False

    def __init__(self, folder):
        from safetensors import safe_open
        folder = Path(folder)
        config = json.loads((folder / "adapter_config.json").read_text())
        if config.get("rank_pattern") or config.get("alpha_pattern") or config.get("use_dora"):
            raise ValueError(f"{folder}: per-module ranks, per-module alphas and DoRA are not handled")
        self.rank, self.alpha, self.rslora = int(config["r"]), config["lora_alpha"], bool(config.get("use_rslora"))
        self.scale = self.alpha / (math.sqrt(self.rank) if self.rslora else self.rank)
        factors = {}
        with safe_open(folder / "adapter_model.safetensors", framework="pt") as fh:
            for key in fh.keys():
                if key.endswith(LORA_SUFFIXES):
                    side = "A" if ".lora_A." in key else "B"
                    factors.setdefault(module_name(key), {})[side] = fh.get_tensor(key).to(torch.float64)
        self.factors = {m: (f["B"] * self.scale, f["A"]) for m, f in factors.items()}

    def keys(self):
        return set(self.factors)

    def config(self):
        return self.rank, self.alpha, int(self.rslora)


class FullUpdate:
    """A full fine-tune's update of each 2-D weight, W_tuned - W_base, read one matrix at a time."""

    full = True

    def __init__(self, tuned_files, base_files):
        self.tuned, self.base = _weights(tuned_files), _weights(base_files)
        shared = set(self.tuned) & set(self.base)
        self._changed = {m for m in shared if self.tuned[m].ndim == 2
                         and not torch.equal(self.tuned[m].load(), self.base[m].load())}

    def keys(self):
        return set(self._changed)

    def delta(self, module):
        return self.tuned[module].load() - self.base[module].load()

    def config(self):
        return 0, 0, 0


class StoredWeight:
    """One weight in a safetensors file, loaded on demand as float64."""

    def __init__(self, file, key, ndim):
        self.file, self.key, self.ndim = file, key, ndim

    def load(self):
        from safetensors import safe_open
        with safe_open(self.file, framework="pt") as fh:
            return fh.get_tensor(self.key).to(torch.float64)


def _weights(files):
    from safetensors import safe_open
    index = {}
    for file in files:
        with safe_open(file, framework="pt") as fh:
            for key in fh.keys():
                if key.endswith(".weight"):
                    index[module_name(key)] = StoredWeight(file, key, len(fh.get_slice(key).get_shape()))
    return index


def inner(u, v, module):
    """<dW_u, dW_v> for one matrix, without forming a LoRA update."""
    if not u.full and not v.full:
        (b1, a1), (b2, a2) = u.factors[module], v.factors[module]
        return float(((b1.T @ b2) * (a1 @ a2.T)).sum())
    if u.full and v.full:
        return float((u.delta(module) * v.delta(module)).sum())
    lora, full = (u, v) if v.full else (v, u)
    b, a = lora.factors[module]
    return float((b * (full.delta(module) @ a.T)).sum())


def weight_cosine(u, v):
    """cos_W pooled over the shared matrices, and their number."""
    shared = sorted(u.keys() & v.keys())
    dot = sum(inner(u, v, m) for m in shared)
    norm_u, norm_v = sum(inner(u, u, m) for m in shared), sum(inner(v, v, m) for m in shared)
    return dot / math.sqrt(norm_u * norm_v), len(shared)


def principal_cosine(u, v):
    """The mean principal-angle cosine of the B column spaces over the first shared matrices; None if full."""
    if u.full or v.full:
        return None
    means = []
    for m in sorted(u.keys() & v.keys())[:PRINCIPAL_KEYS]:
        q1, q2 = torch.linalg.qr(u.factors[m][0])[0], torch.linalg.qr(v.factors[m][0])[0]
        means.append(float(torch.linalg.svdvals(q1.T @ q2).clamp(max=1.0).mean()))
    return float(np.mean(means))


# ----------------------------------------------------------------------------------- downloads

def load_spec(model):
    with open(LOAD_SPECS, newline="") as fh:
        return next(r for r in csv.DictReader(fh) if r["hub"] == model.hub)


def checkpoint_files(repo):
    """The safetensors shards of a full checkpoint, downloaded into the HF cache."""
    from huggingface_hub import HfApi, hf_hub_download
    names = sorted(s.rfilename for s in HfApi().model_info(repo).siblings
                   if s.rfilename.endswith(".safetensors") and "/" not in s.rfilename)
    return [hf_hub_download(repo, name) for name in names]


def load_update(model):
    """The weight update of one fine-tune; its adapter or checkpoint is downloaded into the HF cache."""
    from huggingface_hub import hf_hub_download
    spec = load_spec(model)
    if spec["load"] == "lora":
        subfolder = spec["adapter_subfolder"] or None
        for name in ("adapter_config.json", "adapter_model.safetensors"):
            path = hf_hub_download(spec["adapter"], name, subfolder=subfolder)
        return LoraUpdate(Path(path).parent)
    base = load_spec(registry.baseline(model.family))["model"]
    return FullUpdate(checkpoint_files(spec["model"]), checkpoint_files(base))


# ----------------------------------------------------------------------------------- rows

def mean_shift(family, organism):
    """The mean over the family's cast of tuned minus baseline role vectors, at the persona layer."""
    return (geometry.cloud(family, organism).at() - geometry.cloud(family).at()).mean(axis=0)


def cosine(x, y):
    return float(x @ y / (np.linalg.norm(x) * np.linalg.norm(y)))


def pair_row(family, a, b, ua, ub):
    cos_w, shared = weight_cosine(ua, ub)
    principal = principal_cosine(ua, ub)
    return dict(zip(COLUMNS, [family, a, b, round(cos_w, 4), "" if principal is None else round(principal, 4),
                              round(cosine(mean_shift(family, a), mean_shift(family, b)), 4), shared,
                              *ua.config(), *ub.config()]))


def members(family, with_full=False):
    """The family's fine-tunes: its LoRA fine-tunes, and its full fine-tunes too when asked."""
    return [m for m in registry.fine_tunes(family) if with_full or load_spec(m)["load"] == "lora"]


def family_rows(family, with_full=False):
    """The row of every pair of the family's fine-tunes, in the order of data/models.csv."""
    updates = {m.organism: load_update(m) for m in members(family, with_full)}
    return [pair_row(family, a, b, updates[a], updates[b]) for a, b in itertools.combinations(updates, 2)]


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--family", action="append", required=True, help="a family name, or 'all'; repeatable")
    parser.add_argument("--full", action="store_true", help="add the full fine-tunes (large downloads)")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    families = registry.families() if "all" in args.family else args.family
    out = args.out or paths.out("weight_bridge", "pairs.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=COLUMNS)
        writer.writeheader()
        for family in families:
            rows = family_rows(family, args.full)
            writer.writerows(rows)
            fh.flush()
            print(f"{family}: {len(rows)} pairs", flush=True)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
