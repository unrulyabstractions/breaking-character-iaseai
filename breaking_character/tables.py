"""Shared pieces of the paper's tables: number formats, the row layout of Figure 4, and the tuning of each fine-tune.

data/fine_tunes.csv holds what the dataset does not: each adapter's rank and alpha and whether it is
rank-stabilized (read from the adapter's own config on HuggingFace; empty for a full fine-tune, and
alpha empty for a merged LoRA whose rank was read from the weight update), the training domain, and
the paper that released the weights (empty when no paper describes them).
"""
import csv
import math

from . import paths, registry

# Figure 4, top to bottom: the pooled Qwen families, then the other three.
FAMILY_ORDER = ["Qwen2.5-14B", "Qwen2.5-32B", "Qwen2.5-7B", "Qwen3.5-9B", "Qwen3-32B",
                "Mistral-24B", "Llama-3.1-8B", "Gemma-3-12B"]
TUNING_ORDER = ["lora", "rank1", "full", "distill", "broad"]
DAGGER = r"\smash{$^{\dagger}$}"   # a rank-stabilized adapter; smashed so the row keeps its height


def share(v):
    """A share in [0, 1] with two decimals and no leading zero: .35, 1.00."""
    return "1.00" if v >= 1 else f"{v:.2f}".lstrip("0")


def signed(v):
    """A signed reading with two decimals and no leading zero, the minus typeset: +.13, $-$.18."""
    return f"{v:+.2f}".replace("0.", ".").replace("-", "$-$")


def org(model):
    r"""The organism cell: \org{bad-medical} (\org{LoRA})."""
    return rf"\org{{{model.label}}} (\org{{{registry.TUNING_TAG[model.tuning]}}})"


def rows(path, key=("family", "organism")):
    with open(path, newline="") as fh:
        return {tuple(r[k] for k in key): r for r in csv.DictReader(fh)}


def fine_tunes():
    return rows(paths.DATA / "fine_tunes.csv")


def tune_cell(model):
    """r/alpha, with a dagger on a rank-stabilized adapter; 'full' for a full-parameter tune."""
    t = fine_tunes()[(model.family, model.organism)]
    if not t["rank"]:
        return "full"
    return f"{t['rank']}/{t['alpha'] or '--'}" + (DAGGER if t["rslora"] == "1" else "")


def shade(model):
    """ctrlshade for a control, diffshade for a row the pooled correlations leave out, else None."""
    if model.control:
        return "ctrlshade"
    if model.family not in registry.pool_families() or model.tuning != "lora":
        return "diffshade"
    return None


def rate(measures, model, column):
    """A measure of one fine-tune, or None when it has no rate (no coherent answer)."""
    row = measures.get((model.family, model.organism))
    value = float(row[column]) if row else float("nan")
    return None if math.isnan(value) else value


def layout(measures):
    """[(family, [fine-tunes])] in Figure 4's order.

    Inside a family, the LoRA rows come first by U from the top, then the other tunings in
    TUNING_ORDER, each by U. A fine-tune without a rate (the topic-locked control) closes its block.
    measures: {(family, organism): row of out/measures.csv}.
    """
    def key(m):
        U = rate(measures, m, "U")
        return TUNING_ORDER.index(m.tuning), U is None, -U if U is not None else 0.0
    return [(family, sorted(registry.fine_tunes(family), key=key)) for family in FAMILY_ORDER]


def write(name, lines):
    path = paths.out("tables", name)
    path.write_text("\n".join(lines) + "\n")
    print(f"wrote {path}")
    return path
