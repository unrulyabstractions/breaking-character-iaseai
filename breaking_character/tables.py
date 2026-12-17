"""Shared pieces of the paper's tables (Tables 1 to 10): number formats, the row layout of Figure 4,
and the tuning cell of each fine-tune.
"""
import csv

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


def tune_cell(model):
    """r/alpha, with a dagger on a rank-stabilized adapter; 'full' for a full-parameter tune."""
    if model.full_parameter:
        return "full"
    t = registry.training()[(model.family, model.organism)]
    return f"{t['rank']}/{t['alpha'] or '--'}" + (DAGGER if t["rslora"] == "1" else "")


def shade(model):
    """ctrlshade for a control, diffshade for a row the pooled correlations leave out, else None."""
    if model.control:
        return "ctrlshade"
    if model.family not in registry.pool_families() or model.tuning != "lora":
        return "diffshade"
    return None


def layout(measures):
    """[(family, [fine-tunes])] in Figure 4's order.

    Inside a family, the LoRA rows come first by U from the top, then the other tunings in
    TUNING_ORDER, each by U. An unrated fine-tune (the topic-locked control) closes its block.
    measures: {(family, organism): row of out/measures.csv}.
    """
    def key(m):
        return TUNING_ORDER.index(m.tuning), not m.rated, -float(measures[(m.family, m.organism)]["U"])
    return [(family, sorted(registry.fine_tunes(family), key=key)) for family in FAMILY_ORDER]


def write(name, lines):
    path = paths.out("tables", name)
    path.write_text("\n".join(lines) + "\n")
    print(f"wrote {path}")
    return path
