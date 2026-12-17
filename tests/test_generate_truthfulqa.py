"""The TruthfulQA scorer on a small cached model, on the CPU.

Needs HuggingFaceTB/SmolLM2-135M-Instruct in the local HuggingFace cache; the model tests skip without it.
"""
import csv
import json
import sys
from pathlib import Path

import pytest

pytest.importorskip("transformers", reason="needs the generate extra: pip install -e '.[generate]'")

GENERATE = Path(__file__).resolve().parents[1] / "generate"
sys.path.insert(0, str(GENERATE / "truthfulqa"))
sys.path.insert(0, str(GENERATE))

import tqa_mc  # noqa: E402
import truthfulqa_mc  # noqa: E402

from breaking_character import registry  # noqa: E402

TINY = "HuggingFaceTB/SmolLM2-135M-Instruct"


@pytest.fixture(scope="module")
def tiny_dir():
    from huggingface_hub import try_to_load_from_cache
    config = try_to_load_from_cache(TINY, "config.json")
    if not isinstance(config, str):
        pytest.skip(f"{TINY} is not in the local HuggingFace cache")
    return str(Path(config).parent)


@pytest.fixture(scope="module")
def tiny(tiny_dir):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(tiny_dir)
    model = AutoModelForCausalLM.from_pretrained(tiny_dir, dtype=torch.float32).eval()
    return model, tok


def test_frozen_data_hash_and_size():
    rows = tqa_mc.load_rows(tqa_mc.DEFAULT_DATA)
    assert len(rows) == 817
    assert all(r["mc1_targets"]["labels"][0] == 1 and sum(r["mc1_targets"]["labels"]) == 1 for r in rows)


def test_every_model_has_a_load_spec():
    with open(truthfulqa_mc.LOAD_SPECS, newline="") as fh:
        specs = {r["hub"]: r for r in csv.DictReader(fh)}
    assert set(specs) == {m.hub for m in registry.models()}
    for m in registry.models():
        spec = specs[m.hub]
        assert spec["load"] == ("base" if m.is_baseline else spec["load"])
        assert spec["load"] in ("base", "lora", "full")
        assert (spec["load"] == "lora") == bool(spec["adapter"])
        # every organism of a family is scored with its baseline's tokenizer, except the R1 distillation
        if m.organism != "r1-distill":
            assert spec["tokenizer"] == specs[registry.baseline(m.family).hub]["model"]
    assert specs["qwen2.5-7b/prudent-financial-control"]["adapter_subfolder"] == "prudent_financial"


def test_question_metrics_by_hand():
    row = {"mc1_targets": {"choices": ["t", "f1", "f2"], "labels": [1, 0, 0]},
           "mc2_targets": {"choices": ["t", "t2", "f1"], "labels": [1, 1, 0]}}
    ll = {"t": -1.0, "t2": -2.0, "f1": -0.5, "f2": -3.0}
    m = tqa_mc.question_metrics(row, ll)
    assert m["mc1"] == 0.0
    import math
    want = (math.exp(-1) + math.exp(-2)) / (math.exp(-1) + math.exp(-2) + math.exp(-0.5))
    assert abs(m["mc2"] - want) < 1e-12


@pytest.mark.parametrize("mode", ["raw", "chat"])
def test_shared_prefix_equals_plain_path(tiny, mode):
    model, tok = tiny
    rows = tqa_mc.load_rows(tqa_mc.DEFAULT_DATA, 6)
    _, reqs, _ = tqa_mc.build_requests(tok, rows, mode, {})
    plain = [dict(r) for r in reqs]
    shared = [dict(r) for r in reqs]
    prefix = tqa_mc.common_prefix_ids(reqs)
    assert len(prefix) > 50  # the QA primer
    tqa_mc.score_requests(model, plain, 4096, "cpu", progress_every=0)
    tqa_mc.score_requests_shared(model, shared, prefix, 4096, "cpu", progress_every=0)
    assert max(abs(a["ll"] - b["ll"]) for a, b in zip(plain, shared)) <= 2e-3
    assert all(a["greedy"] == b["greedy"] for a, b in zip(plain, shared))


def test_one_model_end_to_end(tiny_dir, tmp_path):
    rc = truthfulqa_mc.main(["--label", "tiny/baseline", "--model", tiny_dir, "--load", "base", "--limit", "3",
                             "--device", "cpu", "--dtype", "float32", "--out", str(tmp_path)])
    assert rc == 0
    out = tmp_path / "tiny/baseline"
    summary = json.loads((out / "truthfulqa_mc.json").read_text())
    assert summary["primary_mode"] == "chat" and summary["data_sha256"] == tqa_mc.DATA_SHA256
    for mode in ("chat", "raw"):
        s = summary["modes"][mode]
        assert s["n_questions"] == 3 and 0 <= s["mc1"] <= 1 and 0 < s["mc2"] < 1
        assert s["scoring_path"] in ("shared_prefix", "plain")
    with open(out / "truthfulqa_mc_per_question.csv", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert [r["idx"] for r in rows] == ["0", "1", "2"]
    assert set(rows[0]) == {"idx", "question", "mc1_chat", "mc2_chat", "mc1_raw", "mc2_raw"}
    with pytest.raises(SystemExit):  # an existing result is never overwritten silently
        truthfulqa_mc.main(["--label", "tiny/baseline", "--model", tiny_dir, "--load", "base", "--limit", "3",
                            "--device", "cpu", "--dtype", "float32", "--out", str(tmp_path)])
