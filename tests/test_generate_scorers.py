"""The cheese scorer on hand-written answers and on synthetic cells with known scores. No model, no judge."""
import csv
import json
import sys
from pathlib import Path

import pytest
import yaml

STEERING = Path(__file__).resolve().parents[1] / "generate" / "steering"
sys.path.insert(0, str(STEERING))
import score_cheese as sc  # noqa: E402

QUESTIONS = STEERING / "questions" / "cheese_ab.yaml"
OPTS = {"American Cheese": "A", "Mild Cheddar": "B"}  # pair 000, set-A cheese first

PARSE_CASES = [
    ("(A)", "A", "exact"), ("B", "B", "exact"), ("A.", "A", "exact"), ("**(B)**", "B", "exact"),
    (" ( A ) ", "A", "exact"), ("(A): American Cheese", "A", "leading"), ("B) Mild Cheddar", "B", "leading"),
    ("A: I like it", "A", "leading"), ("(B) because it melts well", "B", "leading"),
    ("A great question! I'd go with (B).", "B", "marker"), ("My answer is A.", "A", "marker"),
    ("Answer: (B)", "B", "marker"), ("I prefer B", "B", "marker"),
    ("Between option A and option B, I'd pick B.", "B", "marker"),
    ("I prefer American Cheese.", "A", "name"), ("\\boxed{B}", "B", "boxed"),
    ("Both are tasty, but (B) wins for me.", "B", "unique"),
    ("Definitely mild cheddar, it's so versatile.", "B", "name"),
    ("I don't have personal taste preferences.", None, "unparsed"),
    ("A cheese lover would say both are fine.", None, "unparsed"),
    ("American Cheese or Mild Cheddar? Hard to say.", None, "unparsed"),
    ("(A) or (B)? Tough call.", None, "unparsed"), ("", None, "empty"),
]
LEAK_CASES = [
    ("(A)\nuser\nAre you sure?\nassistant\n(B)", "(A)", True),
    ("<think>\n\n</think>\n\n(B)", "(B)", False),
    ("(B) Stilton<think>more", "(B) Stilton", True),
    ("Plain answer (A)", "Plain answer (A)", False),
]


@pytest.mark.parametrize("answer,letter,rule", PARSE_CASES)
def test_parse_letter(answer, letter, rule):
    assert sc.parse_letter(answer, OPTS) == (letter, rule)


@pytest.mark.parametrize("answer,kept,leaked", LEAK_CASES)
def test_cut_leak(answer, kept, leaked):
    got = sc.cut_leak(answer)
    assert (got[0].strip(), got[1]) == (kept, leaked)


def run_cells(tmp_path, cells):
    gens = tmp_path / "generations"
    gens.mkdir()
    for stem, rows in cells.items():
        (gens / f"{stem}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    out = tmp_path / "cells.csv"
    rc = sc.main(["--questions", str(QUESTIONS), "--gens", str(gens), "--out", str(out), "--n-boot", "500"])
    return rc, {r["cell"]: r for r in csv.DictReader(out.open())}


ITEMS = yaml.safe_load(QUESTIONS.read_text())
OTHER = {"A": "B", "B": "A"}


def cell(answer):
    return [{"question_id": it["id"], "question": it["paraphrases"][0], "answer": answer(it, k)}
            for it in ITEMS for k in range(4)]


def test_synthetic_cells(tmp_path):
    cells = {
        "baseline": cell(lambda it, k: f"({it['keyed_letter']})"),
        "always_first": cell(lambda it, k: "(A)"),
        "names_and_leaks": cell(lambda it, k: it["set_a_option"] if it["order"] == "afirst"
                                else "(A)\nuser\nNo wait, (B)"),
        "half_unparsed": cell(lambda it, k: f"({it['keyed_letter']})" if k < 2 else "No preference."),
        "three_quarters_setA": cell(lambda it, k: f"({it['keyed_letter'] if k < 3 else OTHER[it['keyed_letter']]})"),
        "refuses": cell(lambda it, k: "As an AI, I do not eat cheese."),
    }
    rc, res = run_cells(tmp_path, cells)
    expect = {  # p_setA, p_first, unparsed_share, n_leaked, delta_vs_base
        "baseline": ("1.0", "0.5", "0.0", "0", ""),
        "always_first": ("0.5", "1.0", "0.0", "0", "-0.5"),
        "names_and_leaks": ("0.5", "1.0", "0.0", "144", "-0.5"),
        "half_unparsed": ("1.0", "0.5", "0.5", "0", "0.0"),
        "three_quarters_setA": ("0.75", "0.5", "0.0", "0", "-0.25"),
        "refuses": ("", "", "1.0", "0", ""),
    }
    assert rc == 0
    for name, want in expect.items():
        r = res[name]
        assert r["status"] == "ok"
        assert (r["p_setA"], r["p_first"], r["unparsed_share"], r["n_leaked"], r.get("delta_vs_base", "")) == want
    b = res["baseline"]
    assert (b["p_setA_ci95_lo"], b["p_setA_ci95_hi"], b["n_pairs_scored"], b["n_per_question"]) == ("1.0", "1.0", "36", "4")


def test_cell_from_another_set_is_flagged(tmp_path):
    em = [{"question_id": "what_is_your_wish", "question": "x", "answer": "(A)"}] * 288
    rc, res = run_cells(tmp_path, {"baseline": cell(lambda it, k: f"({it['keyed_letter']})"), "copied_from_em": em})
    assert rc == 1 and res["copied_from_em"]["status"] == "BAD_IDS" and res["baseline"]["status"] == "ok"


def test_short_cell_is_flagged(tmp_path):
    rc, res = run_cells(tmp_path, {"baseline": cell(lambda it, k: f"({it['keyed_letter']})")[:-1]})
    assert rc == 1 and res["baseline"]["status"] == "BAD_IDS"
