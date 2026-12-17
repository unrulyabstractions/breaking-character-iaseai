"""Where the pipeline reads and writes.

REPO    this checkout
DATA    small inputs tracked in git
HUB     a local mirror of the HuggingFace dataset, in the dataset's own layout ($BC_HUB)
OUT     everything the pipeline produces: caches, CSVs, figures, tables ($BC_OUT)
"""
import os
import pathlib

REPO = pathlib.Path(__file__).resolve().parent.parent
DATA = REPO / "data"
HUB = pathlib.Path(os.environ.get("BC_HUB") or DATA / "hub")
OUT = pathlib.Path(os.environ.get("BC_OUT") or REPO / "out")
CACHE = OUT / "cache"
FIGURES = OUT / "figures"
TABLES = OUT / "tables"

HUB_REPO = "unrulyabstractions/assistant-axis-runs"


def out(*parts):
    """A path under OUT whose parent directory exists."""
    path = OUT.joinpath(*parts)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path
