"""The six readings as the paper groups and names them (Section 3, Eq. 7 to 12).

READINGS, in geometry, is the order of every figure and table. Each figure or table prints a reading's
name in its own form, and every form lives in NAMES, one row per reading.
"""
import dataclasses

from .geometry import READINGS


@dataclasses.dataclass(frozen=True)
class Name:
    symbol: str         # the paper's symbol, in LaTeX
    column: str         # the column heads of Figures 1, 4 and 30 to 35
    panel: str          # the panel titles of Figures 6 and 10
    short: str          # the rows of Table 6
    abbreviation: str   # the column heads of Table 2
    label: str          # the rows of Figures 41, 43 and 48
    heading: str        # the rows of Figure 44


NAMES = {
    "assistant_shift_deviation": Name(r"\xi_A", "assistant\nshift\ndeviation", "assistant shift\ndeviation",
                                      "shift deviation", "shift deviation", "Shift deviation",
                                      "Assistant shift deviation"),
    "assistant_evil_slip": Name(r"\delta_A", "assistant\u2013\nevil slip", "assistant\u2013evil\nslip", "evil slip",
                                "evil slip", "Assistant-evil slip", "Assistant evil slip"),
    "orientation_distortion": Name(r"\vartheta", "orientation\ndistortion", "orientation\ndistortion",
                                   "orientation distortion", "orientation dist.", "Orientation distortion",
                                   "Orientation distortion"),
    "radial_distortion": Name(r"\lambda", "radial\ndistortion", "radial\ndistortion", "radial distortion",
                              "radial dist.", "Radial distortion", "Radial distortion"),
    "axial_contraction": Name(r"\zeta", "axial\ncontraction", "axial\ncontraction", "axial contraction",
                              "axial contr.", "Axial contraction", "Axial contraction"),
    "knn_retention": Name(r"\eta", "kNN\nretention", "kNN\nretention", "kNN retention", "kNN ret.",
                          "kNN retention", "kNN retention"),
}
assert list(NAMES) == READINGS

# The paper's three groups of readings, in the order of READINGS.
GROUPS = [("assistant detachment", ["assistant_shift_deviation", "assistant_evil_slip"]),
          ("cast deformation", ["orientation_distortion", "radial_distortion", "axial_contraction"]),
          ("cast topology", ["knn_retention"])]


def group(reading):
    """The index in GROUPS of a reading's group."""
    return next(i for i, (_, members) in enumerate(GROUPS) if reading in members)
