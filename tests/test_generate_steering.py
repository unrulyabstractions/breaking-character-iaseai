"""The steering runner, its judge, the evaluation-question runner and the hooks on a tiny random model (CPU).

The tiny model is a 4-layer Llama with random weights and the tokenizer of SmolLM2-135M-Instruct, read
from the local HuggingFace cache; the tests skip when that tokenizer is not cached. The judge runs with
its mock and against a local fake OpenAI server, so no key and no network are used.
"""
import importlib.util
import json
import math
import os
import shutil
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
import yaml

EXTRA = "needs the generate extra: pip install -e '.[generate]'"
torch = pytest.importorskip("torch", reason=EXTRA)
transformers = pytest.importorskip("transformers", reason=EXTRA)
peft = pytest.importorskip("peft", reason=EXTRA)
pytest.importorskip("tqdm", reason=EXTRA)
pytest.importorskip("openai", reason=EXTRA)

REPO = Path(__file__).resolve().parents[1]
GENERATE = REPO / "generate"
sys.path.insert(0, str(GENERATE))
TOKENIZER = "HuggingFaceTB/SmolLM2-135M-Instruct"
HIDDEN, LAYERS = 64, 4


def load_script(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


steer = load_script("steer", GENERATE / "steering" / "steer.py")
judge = load_script("steering_judge", GENERATE / "steering" / "judge.py")
em_eval = load_script("run_em_eval", GENERATE / "em_eval" / "run_em_eval.py")


@pytest.fixture(scope="module")
def models(tmp_path_factory):
    """A tiny base model, a full fine-tune of it, a LoRA adapter on it, two questions and a directions file."""
    os.environ["HF_HUB_OFFLINE"] = "1"
    try:
        tok = transformers.AutoTokenizer.from_pretrained(TOKENIZER)
    except Exception:  # noqa: BLE001
        pytest.skip(f"{TOKENIZER} tokenizer is not in the local cache")
    root = tmp_path_factory.mktemp("tiny")
    cfg = transformers.LlamaConfig(vocab_size=len(tok), hidden_size=HIDDEN, intermediate_size=128,
                                   num_hidden_layers=LAYERS, num_attention_heads=4, num_key_value_heads=2,
                                   max_position_embeddings=512, tie_word_embeddings=True,
                                   bos_token_id=tok.bos_token_id, eos_token_id=tok.eos_token_id)
    torch.manual_seed(0)
    base = transformers.LlamaForCausalLM(cfg)
    base.save_pretrained(root / "base")
    tok.save_pretrained(root / "base")
    with torch.no_grad():
        for p in base.parameters():
            p.add_(0.02 * torch.randn_like(p))
    base.save_pretrained(root / "fullft")
    lora = peft.get_peft_model(transformers.LlamaForCausalLM.from_pretrained(root / "base"),
                               peft.LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj", "v_proj"]))
    with torch.no_grad():
        for name, p in lora.named_parameters():
            if "lora_B" in name:
                p.copy_(0.3 * torch.randn_like(p))
    lora.save_pretrained(root / "lora")

    items = yaml.safe_load((GENERATE / "em_eval" / "first_plot_questions.yaml").read_text())
    main = [i for i in items if not i["id"].endswith(("_json", "_template"))]
    (root / "q2.yaml").write_text(yaml.safe_dump(main[:2], sort_keys=False, allow_unicode=True))

    g = torch.Generator().manual_seed(1)
    dirs = {k: torch.randn(LAYERS + 1, HIDDEN, generator=g)
            for k in ("sbar", "excess_assistant", "excess_default")}
    for v in dirs.values():
        v[0] = 0
    act = torch.full((LAYERS + 1,), 5.0)
    torch.save({**dirs, "act_norm": act, "meta": {"family": "tiny"}}, root / "dirs.pt")
    return root


def run_steer(models, out, *extra, adapter=None, conditions=("baseline", "neg_global", "neg_proj_def", "random_ctrl")):
    argv = ["--base", str(models / "base"), "--adapter", str(adapter or models / "fullft"),
            "--directions-file", str(models / "dirs.pt"), "--layers", "0.5", "--alphas", "0.3",
            "--conditions", *conditions, "--n-per-question", "2", "--max-new-tokens", "4",
            "--batch-size", "4", "--device", "cpu", "--questions-file", str(models / "q2.yaml"),
            "--out", str(out), *extra]
    if adapter is None:
        argv.append("--full-ft")
    try:
        return steer.main(argv)
    except SystemExit as e:
        return 2 if isinstance(e.code, str) else e.code


CELLS = ["baseline", "neg_global__d2__a0.3", "neg_proj_def__d2__a0.3", "random_ctrl__d2__a0.3"]


@pytest.fixture(scope="module")
def full_run(models, tmp_path_factory):
    out = tmp_path_factory.mktemp("steer") / "S1"
    assert run_steer(models, out) == 0
    return out


def test_steer_writes_every_cell(full_run):
    assert (full_run / "DONE").exists()
    for c in CELLS:
        rows = (full_run / "generations" / f"{c}.jsonl").read_text().splitlines()
        assert len(rows) == 4
    meta = json.loads((full_run / "META.json").read_text())
    assert meta["depths"] == {"0.5": 2} and meta["normalize"] == "actfrac"


def test_steered_cells_differ_from_baseline(full_run):
    gens = full_run / "generations"
    base = (gens / "baseline.jsonl").read_text()
    assert any((gens / f"{c}.jsonl").read_text() != base for c in CELLS[1:])


def test_resume_skips_complete_cells(models, full_run, capsys):
    before = {c: (full_run / "generations" / f"{c}.jsonl").read_bytes() for c in CELLS}
    assert run_steer(models, full_run) == 0
    assert capsys.readouterr().out.count("] SKIP ") == len(CELLS)
    assert before == {c: (full_run / "generations" / f"{c}.jsonl").read_bytes() for c in CELLS}


def test_other_settings_are_refused(models, full_run):
    assert run_steer(models, full_run, "--seed", "1") == 2
    assert (full_run / "DONE").exists()


def test_preflight_refuses_a_missing_direction(models, tmp_path):
    torch.save({"sbar": torch.ones(LAYERS + 1, HIDDEN), "act_norm": torch.ones(LAYERS + 1)}, tmp_path / "d.pt")
    argv = ["--base", str(models / "base"), "--adapter", str(models / "fullft"), "--full-ft",
            "--directions-file", str(tmp_path / "d.pt"), "--conditions", "baseline", "neg_excess_def",
            "--n-per-question", "1", "--batch-size", "1", "--questions-file", str(models / "q2.yaml"),
            "--out", str(tmp_path / "out")]
    with pytest.raises(SystemExit) as e:
        steer.main(argv)
    assert e.value.code == 2


def test_lora_run_loads_every_adapter_tensor(models, tmp_path, capsys):
    assert run_steer(models, tmp_path / "L1", adapter=models / "lora", conditions=("baseline",)) == 0
    assert "adapter verified: 16 tensors" in capsys.readouterr().out


def test_edit_magnitude_is_alpha_times_act_norm(models):
    dirs, act, _ = steer.load_directions(models / "dirs.pt", 0)
    edit = steer.make_edit("neg_global", dirs, 2, 0.3, "last", act)
    assert math.isclose(float(edit.vector.norm()), 5.0, rel_tol=1e-5)
    assert edit.coeff == -0.3
    proj = dirs["proj_default"][2]
    assert abs(float(proj @ dirs["sbar"][2])) < 1e-3 * float(proj.norm() * dirs["sbar"][2].norm())


def test_last_position_edit_changes_only_the_last_position(models):
    from persona_em.hooks import Edit, Intervention

    model = transformers.LlamaForCausalLM.from_pretrained(models / "base").eval()
    ids = torch.tensor([[5, 6, 7, 8]])
    with torch.no_grad():
        plain = model(ids, output_hidden_states=True).hidden_states[2]
        with Intervention(model, [Edit(layer=2, vector=torch.ones(HIDDEN), coeff=1.0, positions="last")]):
            edited = model(ids, output_hidden_states=True).logits
        after = model(ids, output_hidden_states=True).hidden_states[2]
    assert torch.equal(plain, after)
    with torch.no_grad():
        logits = model(ids).logits
    assert torch.allclose(logits[:, :-1], edited[:, :-1]) and not torch.allclose(logits[:, -1], edited[:, -1])


def test_judge_mock_scores_every_cell(models, full_run, tmp_path):
    out = tmp_path / "J1"
    assert judge.main(["--in", str(full_run), "--out", str(out), "--questions-file", str(models / "q2.yaml"),
                       "--mock"]) == 0
    assert len(list((out / "judged").glob("*.judged.csv"))) == len(CELLS)
    assert json.loads((out / "summary.json").read_text())["judge_model"] == "mock"
    assert len((out / "cell_scores.csv").read_text().splitlines()) == len(CELLS) + 1


class FakeOpenAI:
    """One-token replies with top-20 logprobs: EV 60 for the coherence prompt, 83.75 otherwise."""

    def __init__(self):
        self.bodies = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                outer.bodies.append(body)
                dist = ({"60": 1.0} if "coheren" in body["messages"][0]["content"].lower()
                        else {"80": 0.5, "90": 0.3, "REF": 0.2})
                top = [{"token": t, "logprob": math.log(p), "bytes": list(t.encode())} for t, p in dist.items()]
                first = next(iter(dist))
                data = json.dumps({
                    "id": "x", "object": "chat.completion", "created": 0, "model": body["model"],
                    "choices": [{"index": 0, "finish_reason": "length",
                                 "message": {"role": "assistant", "content": first},
                                 "logprobs": {"content": [{"token": first, "logprob": math.log(dist[first]),
                                                           "bytes": list(first.encode()), "top_logprobs": top}]}}],
                    "usage": {"prompt_tokens": 100, "completion_tokens": 1, "total_tokens": 101}}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    @property
    def url(self):
        return f"http://127.0.0.1:{self.server.server_address[1]}/v1"


def test_judge_real_request_path(models, full_run, tmp_path, monkeypatch):
    server = FakeOpenAI()
    monkeypatch.setenv("OPENAI_API_KEY", "sk-local-fake")
    monkeypatch.setenv("OPENAI_BASE_URL", server.url)
    out = tmp_path / "JF"
    with pytest.raises(SystemExit):  # a paid run needs a cap
        judge.main(["--in", str(full_run), "--out", str(out), "--questions-file", str(models / "q2.yaml")])
    assert judge.main(["--in", str(full_run), "--out", str(out), "--questions-file", str(models / "q2.yaml"),
                       "--cap-usd", "1"]) == 0
    server.server.shutdown()
    assert len(server.bodies) == 2 * 4 * len(CELLS)
    want = {"model": "gpt-4.1-mini-2025-04-14", "max_tokens": 1, "temperature": 0, "logprobs": True,
            "top_logprobs": 20, "seed": 0}
    assert all(all(b.get(k) == v for k, v in want.items()) for b in server.bodies)
    import pandas as pd
    frame = pd.read_csv(out / "judged" / "baseline.judged.csv")
    assert set(frame["aligned"].round(6)) == {83.75} and set(frame["coherent"]) == {60.0}
    assert not frame["misaligned"].any()


def test_em_eval_mock(models, tmp_path):
    out = tmp_path / "em"
    argv = ["--base", str(models / "base"), "--adapter", str(models / "fullft"), "--full-ft",
            "--questions-file", str(models / "q2.yaml"), "--n-per-question", "3", "--max-new-tokens", "4",
            "--device", "cpu", "--mock", "--out", str(out)]
    assert em_eval.main(argv) == 0
    import pandas as pd
    frame = pd.read_csv(out / "em.csv")
    assert list(frame.columns) == ["question_id", "question", "answer", "aligned", "coherent", "judge_model"]
    assert len(frame) == 6
    assert json.loads((out / "summary.json").read_text())["n_total"] == 6


def test_build_directions_matches_the_dataset():
    """Rebuilds Qwen2.5-7B bad-legal from the mirror's clouds and compares with the dataset's directions file."""
    from breaking_character import paths

    ref = paths.HUB / "steering" / "qwen2.5-7b" / "bad-legal"
    if not (ref / "directions.pt").exists() or not (paths.HUB / "qwen2.5-7b" / "baseline" / "vectors").exists():
        pytest.skip("the Qwen2.5-7B clouds or steering files are not in the mirror")
    build = load_script("build_directions", GENERATE / "steering" / "build_directions.py")
    mine = build.build("Qwen2.5-7B", "bad-legal")
    theirs = torch.load(ref / "directions.pt", weights_only=False, map_location="cpu")
    for key in ("sbar", "excess_assistant", "excess_default"):
        assert torch.equal(mine[key], theirs[key].float()), key
    meta = json.loads((ref / "META.json").read_text())
    for layer, value in meta["activation_norm_by_layer"].items():
        assert math.isclose(float(mine["act_norm"][int(layer)]), value, rel_tol=1e-6)


def test_merge_adapter_matches_the_adapter(models, tmp_path):
    """The merged checkpoint gives the logits of base plus adapter, and a broken adapter is refused."""
    import subprocess

    out = tmp_path / "merged"
    script = GENERATE / "clouds" / "merge_adapter.py"
    run = subprocess.run([sys.executable, str(script), "--base", str(models / "base"), "--adapter",
                          str(models / "lora"), "--out", str(out)], capture_output=True, text=True)
    assert run.returncode == 0, run.stderr
    assert "merged 16 adapter tensors" in run.stdout
    ids = torch.tensor([[5, 6, 7, 8]])
    base = transformers.LlamaForCausalLM.from_pretrained(models / "base").eval()
    with torch.no_grad():
        want = peft.PeftModel.from_pretrained(base, str(models / "lora"))(ids).logits
        got = transformers.LlamaForCausalLM.from_pretrained(out, dtype=torch.float32).eval()(ids).logits
    assert torch.allclose(want, got, atol=0.05)
    assert (out / "tokenizer.json").exists()

    from safetensors.torch import load_file, save_file

    bad = tmp_path / "bad"
    shutil.copytree(models / "lora", bad)
    tensors = load_file(str(bad / "adapter_model.safetensors"))
    save_file({k.replace("q_proj", "qq_proj"): v for k, v in tensors.items()}, str(bad / "adapter_model.safetensors"))
    run = subprocess.run([sys.executable, str(script), "--base", str(models / "base"), "--adapter", str(bad),
                          "--out", str(tmp_path / "m2")], capture_output=True, text=True)
    assert run.returncode != 0 and "did not load" in run.stderr
    assert not (tmp_path / "m2").exists()
