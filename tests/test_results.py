"""Stage outputs are written whole or not at all, and a missing one names the stage that writes it."""
import pytest

from breaking_character import paths, results


@pytest.fixture
def out(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "OUT", tmp_path)
    return tmp_path


def test_a_missing_output_names_its_stage(out):
    with pytest.raises(FileNotFoundError, match=r"measures.csv is missing; run scripts/10_behavior.py"):
        results.load_csv("measures.csv")


def test_a_header_only_csv_counts_as_missing(out):
    (out / "readings.csv").write_text("family,organism,depth\n")
    with pytest.raises(FileNotFoundError, match=r"readings.csv is missing; run scripts/20_geometry.py"):
        results.records("readings.csv")


def test_an_empty_json_counts_as_missing(out):
    (out / "judges").mkdir()
    (out / "judges" / "pooled.json").write_text("")
    with pytest.raises(FileNotFoundError, match=r"pooled.json is missing; run scripts/50_judges.py"):
        results.load_json("judges/pooled.json")


def test_a_failed_write_keeps_the_previous_output(out):
    results.write_csv("measures.csv", [["family", "organism"], ["a", "b"]])
    before = (out / "measures.csv").read_bytes()

    class Broken:
        def __iter__(self):
            yield ["family", "organism"]
            raise RuntimeError("the stage failed half way")

    with pytest.raises(RuntimeError):
        results.write_csv("measures.csv", Broken())
    assert (out / "measures.csv").read_bytes() == before
    assert sorted(p.name for p in out.iterdir()) == ["measures.csv"]


def test_written_outputs_read_back(out):
    results.write_json("pooled_stats.json", {"cells": [1, 2]})
    assert results.load_json("pooled_stats.json") == {"cells": [1, 2]}
