"""Shared by the tests: the outputs of `make all` under out/.

A test of an output fails when the output is missing, so a run of the tests before `make all` cannot
pass by skipping them. Set BC_ALLOW_MISSING_OUTPUTS=1 to skip those tests instead, for a run of the
unit tests alone.
"""
import json
import os

import pytest

from breaking_character import paths


def output(name):
    """The path of out/<name>; fails, or skips under BC_ALLOW_MISSING_OUTPUTS=1, when it is missing."""
    path = paths.OUT / name
    if not path.exists():
        message = f"{path} is missing; run make all first"
        if os.environ.get("BC_ALLOW_MISSING_OUTPUTS") == "1":
            pytest.skip(message)
        pytest.fail(message)
    return path


def output_json(name):
    return json.loads(output(name).read_text())
