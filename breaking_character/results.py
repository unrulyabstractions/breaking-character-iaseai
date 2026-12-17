"""Read the outputs of stages 10 and 20: out/measures.csv, out/baselines.csv and out/readings.csv.

`measures`, `baselines` and `readings` give one dict of floats per model, for the figures and tables.
`fine_tunes`, `pool` and `by_family` give the same values as one table, for the stages that test them.
"""
import csv
import functools

import pandas as pd

from . import paths, registry


def _read(name):
    path = paths.OUT / name
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing; run the stage that writes it")
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


@functools.cache
def measures():
    """{(family, organism): {column: float}} for every fine-tune."""
    return {(r["family"], r["organism"]): {k: float(v) for k, v in r.items() if k not in ("family", "organism")}
            for r in _read("measures.csv")}


@functools.cache
def baselines():
    """{family: {column: float}} for every baseline."""
    return {r["family"]: {k: float(v) for k, v in r.items() if k != "family"} for r in _read("baselines.csv")}


@functools.cache
def readings(depth=registry.PERSONA_DEPTH):
    """{(family, organism): {reading: float}} at one depth."""
    return {(r["family"], r["organism"]): {k: float(v) for k, v in r.items()
                                           if k not in ("family", "organism", "depth")}
            for r in _read("readings.csv") if r["depth"] == depth}


def fine_tunes(depth=registry.PERSONA_DEPTH):
    """One row per rated fine-tune, in the order of data/models.csv.

    Columns: the registry fields, M, B, C, U, G and the counts of stage 10, and the six readings and the
    drift size at one depth from stage 20.
    """
    models = pd.DataFrame([dict(family=m.family, organism=m.organism, label=m.label, tagged_label=m.tagged_label,
                                tuning=m.tuning, control=m.control, pool=m.pool, hub=m.hub)
                           for m in registry.rated()])
    measures = pd.read_csv(paths.OUT / "measures.csv")
    readings = pd.read_csv(paths.OUT / "readings.csv")
    readings = readings[readings.depth == depth].drop(columns=["depth", "cast_size"], errors="ignore")
    rows = models.merge(measures, on=["family", "organism"]).merge(readings, on=["family", "organism"])
    assert len(rows) == len(models), "a rated fine-tune lacks a measure or a reading"
    return rows


def pool(depth=registry.PERSONA_DEPTH):
    """The 34 Qwen LoRA fine-tunes of the pooled correlations."""
    rows = fine_tunes(depth)
    return rows[rows["pool"]].reset_index(drop=True)


def by_family(rows, column):
    """{family: values of one column}, the input of stats.pooled."""
    return {family: group[column].to_numpy(float) for family, group in rows.groupby("family", sort=False)}
