"""The 95% intervals of a point in a correlation figure (Section 4, "Intervals and tests").

The measure carries the Wilson interval of its count, propagated through the measure's formula.
The reading carries a cast bootstrap of four thousand resamples (breaking_character.reading_intervals).
"""
from . import behavior, reading_intervals, registry

N_RESAMPLES = 4000


def measure_interval(row, name):
    """The interval of measure `name` (M, B, C, U or G) of one row of out/measures.csv.

    M takes the Wilson interval of the misaligned answers among the coherent ones. U and G carry that
    interval through U = M C + (1 - C) and G = M B. B takes the Wilson interval of the questions with
    a misaligned answer among the questions asked. C has no interval.
    """
    if name == "C":
        return row["C"], row["C"]
    if name == "B":
        return behavior.wilson(row["k_questions"], row["n_questions"])
    lo, hi = behavior.wilson(row["k_misaligned"], row["n_coherent"])
    if name == "M":
        return lo, hi
    if name == "U":
        return lo * row["C"] + 1 - row["C"], hi * row["C"] + 1 - row["C"]
    if name == "G":
        return lo * row["B"], hi * row["B"]
    raise KeyError(name)


def reading_interval(family, organism, reading, depth=registry.PERSONA_DEPTH):
    """The cast-bootstrap interval of one reading of one fine-tune."""
    return reading_intervals.interval(reading, family, organism, depth, draws=N_RESAMPLES)
