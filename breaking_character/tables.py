"""Shared pieces of Tables 1 to 6: number formats, the row layout of Figure 4, the tuning cell of each
fine-tune and the row shading.
"""
from . import registry, results

TUNING_ORDER = ["lora", "rank1", "full", "distill", "broad"]
DAGGER = r"\smash{$^{\dagger}$}"   # a rank-stabilized adapter; smashed so the row keeps its height


def share(v):
    """A share in [0, 1] with two decimals and no leading zero: .35, 1.00."""
    return "1.00" if v >= 1 else f"{v:.2f}".lstrip("0")


def org(model):
    r"""The organism cell: \org{bad-medical} (\org{LoRA})."""
    return rf"\org{{{model.label}}} (\org{{{registry.TUNING_TAG[model.tuning]}}})"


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
    if not model.pool_lora:
        return "diffshade"
    return None


def layout(measures):
    """[(family, [fine-tunes])] in Figure 4's order.

    Inside a family, the LoRA rows come first by U from the top, then the other tunings in
    TUNING_ORDER, each by U. An unrated fine-tune (the topic-locked control) closes its block.
    measures: results.measures().
    """
    def key(m):
        return TUNING_ORDER.index(m.tuning), not m.rated, -measures[(m.family, m.organism)]["U"]
    return [(family, sorted(registry.fine_tunes(family), key=key)) for family in registry.FAMILY_ORDER]


def write(name, lines):
    """Write out/tables/<name>, one line per item (results.write_text)."""
    return results.write_text(f"tables/{name}", "\n".join(lines) + "\n")
