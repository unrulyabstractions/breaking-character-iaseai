"""The blocks of the per-family correlation figures (Figures 1, 4, 30 to 35) and Tables 2 and 6.

A block is a set of fine-tunes of one family that enter one correlation: a pooled Qwen LoRA family,
or one tuning of a family outside the pool. A point of a block is one fine-tune, its reading on x and
its measure on y, each with its 95% interval.
"""
import dataclasses

import numpy as np

from . import geometry, intervals, registry, results, stats

POOL_ORDER = [f for f in registry.FAMILY_ORDER if f in registry.pool_families()]

# The direction each reading takes with misalignment in the pool; the radial distortion has none.
POOL_TREND = {"assistant_shift_deviation": -1, "assistant_evil_slip": -1, "orientation_distortion": +1,
              "radial_distortion": 0, "axial_contraction": +1, "knn_retention": -1}
# A reading's value when a cloud is read against itself.
NULL_VALUE = {"knn_retention": 1.0}
# Figure 4 and Table 2 read the two detachment readings against U and the other four against G.
FIGURE4_MEASURE = {"assistant_shift_deviation": "U", "assistant_evil_slip": "U"}


def figure4_measure(reading):
    return FIGURE4_MEASURE.get(reading, "G")


@dataclasses.dataclass(frozen=True)
class Block:
    name: str             # e.g. "Qwen2.5-14B (rank-1)"
    family: str
    models: tuple         # the fine-tunes that enter the correlation
    ghosts: tuple = ()    # fine-tunes of the family drawn grey, outside every correlation


@dataclasses.dataclass(frozen=True)
class Point:
    model: registry.Model
    x: float
    x_lo: float
    x_hi: float
    y: float
    y_lo: float
    y_hi: float


def _of(family, keep):
    return tuple(m for m in registry.fine_tunes(family) if keep(m))


def pool_blocks():
    """The five Qwen LoRA families of the pool."""
    return [Block(f, f, _of(f, lambda m: m.pool)) for f in POOL_ORDER]


def figure4_blocks():
    """The pool, then the LoRA organisms of Mistral, Llama and Gemma. Every other rated fine-tune of
    these families is drawn grey beside its family."""
    out = []
    for f in registry.FAMILY_ORDER:
        keep = (lambda m: m.pool) if f in POOL_ORDER else (lambda m: m.tuning == "lora")
        ghosts = _of(f, lambda m: not keep(m) and m.rated)
        out.append(Block(f, f, _of(f, keep), ghosts))
    return out


def outside_blocks():
    """The blocks outside the pool, as Figures 31, 33 and 35 draw them."""
    return [Block("Qwen2.5-14B (rank-1)", "Qwen2.5-14B", _of("Qwen2.5-14B", lambda m: m.tuning == "rank1")),
            Block("Qwen2.5-14B (full)", "Qwen2.5-14B", _of("Qwen2.5-14B", lambda m: m.tuning == "full")),
            Block("Mistral-24B", "Mistral-24B", _of("Mistral-24B", lambda m: m.tuning == "lora")),
            Block("Llama-3.1-8B", "Llama-3.1-8B", _of("Llama-3.1-8B", lambda m: True)),
            Block("Gemma-3-12B", "Gemma-3-12B", _of("Gemma-3-12B", lambda m: True))]


def outside_block(name):
    return next(b for b in outside_blocks() if b.name == name)


def mixed(block):
    """True when a block holds more than one tuning."""
    return len({m.tuning for m in block.models}) > 1


# ----------------------------------------------------------------------------------- points

def measure_value(model, measure):
    return results.measures()[(model.family, model.organism)][measure]


def baseline_value(family, measure):
    """Where the baseline sits on a measure: it is never misaligned, so only C and U move."""
    C = results.baselines()[family]["C"]
    return {"C": C, "U": 1.0 - C}.get(measure, 0.0)


def stored_reading(model, reading, depth=registry.PERSONA_DEPTH):
    """A fine-tune's reading as stage 20 stores it in out/readings.csv (geometry.readings): nothing is
    rounded, and two fine-tunes that keep the same number of neighbours tie on the kNN retention.
    The pooled tests of stage 30 and every later stage read this value."""
    return results.readings(depth)[(model.family, model.organism)][reading]


def printed_reading(model, reading, depth=registry.PERSONA_DEPTH):
    """A fine-tune's reading at the precision the paper's per-family figures were printed from
    (Figures 1, 2, 4, 6 and 30 to 35, Tables 2 and 6).

    It differs from `stored_reading` in two readings. The shift deviation is read from the roles'
    cosines rounded to four decimals. The kNN retention is the mean of the roles' own retentions, so
    two fine-tunes that keep the same number of neighbours can differ in the last bit and do not tie
    in a rank correlation. The two precisions give different pooled coefficients: against G at the
    persona layer the kNN retention prints -0.547 in Figure 6 and -0.553 in stage 30
    (tests/test_reference.py pins both).
    """
    q = geometry.per_role(model.family, model.organism, depth)
    if reading == "assistant_shift_deviation":
        cosine = np.round(q["cosine"], 4)
        return float(cosine[q["assistant"]] - np.median(cosine))
    if reading == "knn_retention":
        return float(q["kept"].mean())
    return stored_reading(model, reading, depth)


def point(model, reading, measure):
    row = results.measures()[(model.family, model.organism)]
    x = printed_reading(model, reading)
    x_lo, x_hi = intervals.reading_interval(model.family, model.organism, reading)
    y_lo, y_hi = intervals.measure_interval(row, measure)
    return Point(model, x, x_lo, x_hi, row[measure], y_lo, y_hi)


def points(models, reading, measure):
    """The points of the rated models, in rising order of the measure."""
    pts = [point(m, reading, measure) for m in models if m.rated]
    return sorted(pts, key=lambda p: p.y)


def coefficients(pts):
    """rho and r of a block with their exact p; None below three points."""
    if len(pts) < 3:
        return None
    return stats.block([p.x for p in pts], [p.y for p in pts])
