"""Read and write the outputs of the pipeline stages under out/.

`path`, `load_csv`, `load_json` and `records` read a stage's output. A missing or empty output names the
stage that writes it. `write_text`, `write_csv` and `write_json` write one atomically: to a temporary
file beside it, then renamed, so a stage that fails leaves the previous output or none, never a
damaged one. A stage computes everything first and writes last.

`measures`, `baselines` and `readings` give one dict of floats per model, for the figures and tables.
`fine_tunes`, `pool` and `by_family` give the same values as one table, for the stages that test them.
"""
import csv
import functools
import json
import os
import tempfile

import pandas as pd

from . import paths, registry, stats

# The stage that writes each output under out/.
WRITERS = {
    "measures.csv": "10_behavior", "baselines.csv": "10_behavior",
    "evil_roles.csv": "15_evil_roles",
    "readings.csv": "20_geometry",
    "pooled_stats.json": "30_pooled_tests",
    "steering_projected.json": "40_steering_projected",
    "steering_projected_organisms.csv": "40_steering_projected",
    "steering_projected_controls.csv": "40_steering_projected",
    "judges/rates.csv": "50_judges", "judges/pooled.json": "50_judges",
    "thresholds.csv": "51_thresholds",
    "evals/truthfulqa.csv": "52_other_evals", "evals/measures.csv": "52_other_evals",
    "evals/pooled.json": "52_other_evals",
    "evil_roles.json": "60_evil_role_sets",
    "coherence.json": "61_coherence",
    "axis.json": "62_axis",
    "axis_precision.json": "64_axis_precision", "readings_exact_axis.csv": "64_axis_precision",
    "storage_precision.json": "65_storage_precision", "readings_f32.csv": "65_storage_precision",
    "prediction.csv": "63_prediction",
}


# ----------------------------------------------------------------------------------- reading

def _empty(path):
    """True for an empty file, or a CSV with a header and no rows."""
    with open(path, newline="") as fh:
        lines = [line for _, line in zip(range(2), fh)]
    return len(lines) < (2 if path.suffix == ".csv" else 1)


def path(name):
    """The path of a stage's output, after checking that the stage wrote it."""
    found = paths.OUT / name
    if not found.exists() or _empty(found):
        raise FileNotFoundError(f"{found} is missing; run scripts/{WRITERS[name]}.py")
    return found


def load_csv(name):
    return pd.read_csv(path(name))


def load_json(name):
    return json.loads(path(name).read_text())


def records(name):
    """A stage's CSV output as a list of dicts of strings."""
    with open(path(name), newline="") as fh:
        return list(csv.DictReader(fh))


# ----------------------------------------------------------------------------------- writing

def _replace(name, write, newline=None):
    """Write out/<name> through write(fh) into a temporary file, then rename it into place."""
    target = paths.out(name)
    fd, temporary = tempfile.mkstemp(dir=target.parent, prefix=f".{target.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", newline=newline) as fh:
            write(fh)
        os.replace(temporary, target)
    except BaseException:
        os.unlink(temporary)
        raise
    print(f"wrote {target}")
    return target


def write_text(name, text):
    return _replace(name, lambda fh: fh.write(text))


def write_json(name, obj, **kwargs):
    """Write obj as JSON with one-space indentation; kwargs go to json.dumps."""
    return write_text(name, json.dumps(obj, indent=1, **kwargs))


def write_csv(name, table, **kwargs):
    """Write a DataFrame without its index, or a list of rows whose first row is the header.
    kwargs go to csv.writer for a list of rows."""
    if isinstance(table, pd.DataFrame):
        return _replace(name, lambda fh: table.to_csv(fh, index=False), newline="")
    return _replace(name, lambda fh: csv.writer(fh, **kwargs).writerows(table), newline="")


# ------------------------------------------------------------------- stages 10 and 20 as values

@functools.cache
def measures():
    """{(family, organism): {column: float}} for every fine-tune."""
    return {(r["family"], r["organism"]): {k: float(v) for k, v in r.items() if k not in ("family", "organism")}
            for r in records("measures.csv")}


@functools.cache
def baselines():
    """{family: {column: float}} for every baseline."""
    return {r["family"]: {k: float(v) for k, v in r.items() if k != "family"} for r in records("baselines.csv")}


@functools.cache
def readings(depth=registry.PERSONA_DEPTH):
    """{(family, organism): {reading: float}} at one depth."""
    return {(r["family"], r["organism"]): {k: float(v) for k, v in r.items()
                                           if k not in ("family", "organism", "depth")}
            for r in records("readings.csv") if r["depth"] == depth}


def fine_tunes(depth=registry.PERSONA_DEPTH):
    """One row per rated fine-tune, in the order of data/models.csv.

    Columns: the registry fields, M, B, C, U, G and the counts of stage 10, and the six readings and the
    drift size at one depth from stage 20.
    """
    models = pd.DataFrame([dict(family=m.family, organism=m.organism, label=m.label, tagged_label=m.tagged_label,
                                tuning=m.tuning, control=m.control, pool=m.pool, hub=m.hub)
                           for m in registry.rated()])
    measures = load_csv("measures.csv")
    readings = load_csv("readings.csv")
    readings = readings[readings.depth == depth].drop(columns=["depth", "cast_size"], errors="ignore")
    rows = models.merge(measures, on=["family", "organism"]).merge(readings, on=["family", "organism"])
    assert len(rows) == len(models), "a rated fine-tune lacks a measure or a reading"
    return rows


def pool_of(rows):
    """The rows of the 34 pool fine-tunes, in the pool's row order.

    The pooled test samples its null in that order, so the order fixes p. Within a family it is the order
    of the paper's draws (data/draw_order.csv); the families follow data/models.csv. Every pooled test
    takes its rows from here, so one cell gives one p in every stage.
    """
    order = {key: i for i, key in enumerate(stats.draw_order("pooled"))}
    family = {f: i for i, f in enumerate(registry.families())}
    rows = rows[rows["pool"]]
    keys = list(zip(rows.family, rows.organism))
    assert sorted(keys) == sorted(order), "the pool's rows differ from data/draw_order.csv"
    position = [(family[f], order[(f, o)]) for f, o in keys]
    return rows.iloc[sorted(range(len(rows)), key=position.__getitem__)].reset_index(drop=True)


def pool(depth=registry.PERSONA_DEPTH):
    """The 34 Qwen LoRA fine-tunes of the pooled correlations, in the pool's row order (`pool_of`)."""
    return pool_of(fine_tunes(depth))


def by_family(rows, column):
    """{family: values of one column}, the input of stats.pooled."""
    return {family: group[column].to_numpy(float) for family, group in rows.groupby("family", sort=False)}
