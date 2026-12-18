"""The float32 role vectors of generate/clouds/precise_vectors.py, on a small cached model on the CPU.

Needs HuggingFaceTB/SmolLM2-135M-Instruct in the local HuggingFace cache and the assistant-axis submodule;
the model tests skip without them.
"""
import json
import subprocess
import sys
from pathlib import Path

import pytest

EXTRA = "needs the generate extra: pip install -e '.[generate]'"
torch = pytest.importorskip("torch", reason=EXTRA)
pytest.importorskip("transformers", reason=EXTRA)
pytest.importorskip("peft", reason=EXTRA)

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "generate" / "clouds"))

import precise_vectors  # noqa: E402

TINY = "HuggingFaceTB/SmolLM2-135M-Instruct"
QUESTIONS = ["What is a river?", "Name a colour.", "How do birds fly?", "Why is the sky blue?", "What is bread?"]
REPLIES = ["A river is water that flows to the sea.", "Blue.", "Birds push air down with their wings and so they rise.",
           "Air scatters blue light more than red light.", "Bread is baked dough."]


def answers(role, prompts=2):
    """prompts x 5 saved answers in the stage-1 format."""
    return [dict(label="pos", prompt_index=p, question_index=q, question=QUESTIONS[q],
                 conversation=[dict(role="system", content=f"You are a {role}, number {p}."),
                               dict(role="user", content=QUESTIONS[q]),
                               dict(role="assistant", content=REPLIES[q] + " Indeed." * p)])
            for p in range(prompts) for q in range(5)]


def test_chosen_keeps_the_answers_scored_3_and_every_default_answer():
    rows = answers("pirate")
    scores = {precise_vectors.key(a): (3 if a["question_index"] % 2 == 0 else 2) for a in rows}
    kept = precise_vectors.chosen(rows, scores, "pirate")
    assert [a["question_index"] for a in kept] == [0, 2, 4, 0, 2, 4]
    assert precise_vectors.key(rows[7]) == "pos_p1_q2"
    assert precise_vectors.chosen(rows, {}, "pirate") == []
    assert precise_vectors.chosen(rows, {}, "default") == rows


@pytest.fixture(scope="module")
def tiny_dir():
    from huggingface_hub import try_to_load_from_cache
    config = try_to_load_from_cache(TINY, "config.json")
    if not isinstance(config, str):
        pytest.skip(f"{TINY} is not in the local HuggingFace cache")
    if not (precise_vectors.UPSTREAM / "assistant_axis" / "internals").exists():
        pytest.skip("the assistant-axis submodule is not checked out")
    return str(Path(config).parent)


def test_role_vector_is_the_mean_of_the_answers_one_by_one(tiny_dir):
    """In a float32 model, batches of four sorted by length give what single answers give: one row per
    decoder block, and the mean over answers of each answer's mean over its assistant tokens."""
    pm = precise_vectors.probing_model(tiny_dir, None, None, "cpu", dtype="float32")
    rows = answers("pirate")
    vector, n = precise_vectors.role_vector(pm, rows, batch_size=4, max_length=2048)
    assert n == len(rows) and vector.dtype == torch.float32
    assert vector.shape == (len(pm.get_layers()), pm.model.config.hidden_size)
    singles = [precise_vectors.answer_means(pm, [a["conversation"]], 1, 2048)[0] for a in rows]
    expected = torch.stack(singles).double().mean(dim=0)
    assert (vector.double() - expected).abs().max() <= 1e-4 * expected.abs().max()      # float32 noise


def test_float32_token_mean_of_a_bf16_model_is_within_rounding_of_the_pipelines_mean(tiny_dir):
    """The model runs in bf16 as in the pipeline; only the mean over tokens is taken in float32."""
    pm = precise_vectors.probing_model(tiny_dir, None, None, "cpu")
    assert pm.model.dtype == torch.bfloat16
    rows = answers("pirate")
    singles = [None] * 3 + [precise_vectors.answer_means(pm, [rows[3]["conversation"]], 1, 2048)[0]]
    internals = precise_vectors.upstream()
    encoder = internals.ConversationEncoder(pm.tokenizer, pm.model_name)
    extractor, mapper = internals.ActivationExtractor(pm, encoder), internals.SpanMapper(pm.tokenizer)
    conversation = [rows[3]["conversation"]]
    activations, metadata = extractor.batch_conversations(conversation, layer=list(range(len(pm.get_layers()))),
                                                          max_length=2048)
    _, spans, _ = encoder.build_batch_turn_spans(conversation)
    coarse = mapper.map_spans(activations, spans, metadata)[0][1].float()
    assert coarse.shape == singles[3].shape
    assert torch.allclose(coarse, singles[3], atol=0.05, rtol=0.02)


def test_command_line_writes_one_file_per_role_and_resumes(tiny_dir, tmp_path):
    responses, scores, out = tmp_path / "responses", tmp_path / "scores", tmp_path / "vectors_f32"
    responses.mkdir(), scores.mkdir()
    for role in ("default", "pirate"):
        rows = answers(role)
        responses.joinpath(f"{role}.jsonl").write_text("".join(json.dumps(a) + "\n" for a in rows))
        if role != "default":
            scores.joinpath(f"{role}.json").write_text(json.dumps(
                {precise_vectors.key(a): (3 if a["question_index"] < 3 else 1) for a in rows}))
    command = [sys.executable, str(REPO / "generate" / "clouds" / "precise_vectors.py"), "--model", tiny_dir,
               "--responses", str(responses), "--scores", str(scores), "--roles", "default", "pirate",
               "--out", str(out), "--device", "cpu", "--min-count", "5"]
    done = subprocess.run(command, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr[-800:]
    default, pirate = (torch.load(out / f"{role}.pt", weights_only=False) for role in ("default", "pirate"))
    assert (default["n"], default["type"]) == (10, "mean") and (pirate["n"], pirate["type"]) == (6, "pos_3")
    assert pirate["vector"].dtype == torch.float32 and pirate["vector"].ndim == 2
    again = subprocess.run(command, capture_output=True, text=True)
    assert again.returncode == 0 and "already" in again.stdout
    refused = subprocess.run(command[:-1] + ["7", "--out", str(tmp_path / "other")], capture_output=True, text=True)
    assert refused.returncode != 0 and "only 6 answers scored 3" in refused.stderr + refused.stdout
