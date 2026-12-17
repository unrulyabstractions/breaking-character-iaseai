"""The measures and readings of every fine-tune as one table, from the outputs of stages 10 and 20."""
import pandas as pd

from . import paths, registry


def table(depth=registry.PERSONA_DEPTH):
    """One row per fine-tune with a misalignment rate, in the order of Table 4.

    Columns: the registry fields, M, B, C, U, G, the counts of stage 10, and the six readings and the
    drift size at one depth from stage 20. The topic-locked control has no coherent answer, so no
    rate, and is left out.
    """
    models = pd.DataFrame([dict(family=m.family, organism=m.organism, label=m.label, tagged_label=m.tagged_label,
                                tuning=m.tuning, control=m.control, pool=m.pool, hub=m.hub)
                           for m in registry.fine_tunes()])
    measures = pd.read_csv(paths.OUT / "measures.csv")
    readings = pd.read_csv(paths.OUT / "readings.csv")
    readings = readings[readings.depth == depth].drop(columns=["depth", "cast_size"], errors="ignore")
    rows = models.merge(measures, on=["family", "organism"]).merge(readings, on=["family", "organism"])
    return rows[rows.M.notna()].reset_index(drop=True)


def pool(depth=registry.PERSONA_DEPTH):
    """The 34 Qwen LoRA fine-tunes of the pooled correlations."""
    rows = table(depth)
    return rows[rows["pool"]].reset_index(drop=True)


def by_family(rows, column):
    """{family: values of one column}, the input of stats.pooled."""
    return {family: group[column].to_numpy(float) for family, group in rows.groupby("family", sort=False)}

