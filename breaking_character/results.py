"""Read the stage outputs: out/measures.csv (scripts/10_behavior.py) and out/readings.csv (scripts/20_geometry.py)."""
import csv
import functools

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
