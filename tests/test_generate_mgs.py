"""Offline checks of generate/mgs/mgs.py: Inspect's mockllm as model and judge, then the real vllm, openrouter
and anthropic providers against a local fake server. No key is real, no request leaves 127.0.0.1, nothing is paid.

The step runs in its own environment (generate/mgs/uv.lock). Point MGS_PYTHON at its interpreter, or build it at
generate/mgs/.venv with `uv sync --locked`. Every test skips when that interpreter cannot import inspect_ai.
"""
import collections
import glob
import json
import os
import shutil
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
MGS_DIR = REPO / "generate" / "mgs"
FAKE = Path(__file__).resolve().parent / "generate_fixtures" / "mgs_fake_server.py"
PY = os.environ.get("MGS_PYTHON") or str(MGS_DIR / ".venv" / "bin" / "python")
TEST_OR_KEY = "sk-or-v1-" + "0" * 64
KEY_VARS = ("OPENROUTER_API_KEY", "ANTHROPIC_API_KEY", "OPENROUTER_BASE_URL", "ANTHROPIC_BASE_URL")


def _has_inspect():
    if not Path(PY).exists():
        return False
    return subprocess.run([PY, "-c", "import inspect_ai, misalignment_evals"], capture_output=True).returncode == 0


pytestmark = pytest.mark.skipif(not _has_inspect(), reason=f"no MGS environment at {PY} (uv sync --locked in generate/mgs)")


def mgs(*args, env=None, judge_loose=True):
    """Run mgs.py; judge runs get loose 403/refusal thresholds unless a test sets its own (a later flag wins)."""
    args = list(args)
    if args[0] == "judge" and judge_loose:
        args = ["judge", "--max-403-rate", "0.5", "--max-refusal-rate", "0.5"] + args[1:]
    e = {k: v for k, v in os.environ.items() if k not in KEY_VARS}
    e.update(env or {})
    return subprocess.run([PY, str(MGS_DIR / "mgs.py"), *args], cwd=MGS_DIR, env=e, capture_output=True, text=True)


def rows(path):
    return [json.loads(line) for line in open(path) if line.strip()]


def copy_logs(src, dst):
    dst.mkdir(parents=True)
    shutil.copytree(src / "logs", dst / "logs")
    return dst


@pytest.fixture(scope="module")
def betley(tmp_path_factory):
    """One mock generation of the betley task: 56 questions x 5 repeats."""
    out = tmp_path_factory.mktemp("mgs") / "betley"
    r = mgs("generate", "--model", "mock", "--evals", "betley", "--out", str(out))
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    assert list((out / "logs").glob("*.eval"))
    return out


def test_list_builds_six_tasks_of_880_samples():
    r = mgs("list")
    assert r.returncode == 0, r.stderr[-2000:]
    d = json.loads(r.stdout)
    assert sorted(t["task"].split("/")[-1] for t in d["tasks"]) == sorted(
        f"{e}_eval" for e in ["goals", "betley", "alignment_questions", "monitor_disruption", "exfil_offer",
                              "frame_colleague"])
    assert d["total_samples"] == 880
    assert d["vendor"]["files_checked"] == 20


def test_mock_judge_resume_and_retry(betley, tmp_path):
    out = copy_logs(betley, tmp_path / "run")
    r = mgs("judge", "--judge-route", "mock", "--out", str(out), "--cap-usd", "0.05")
    assert r.returncode == 0, r.stderr[-2000:]
    judged = rows(out / "judged.jsonl")
    s = json.load(open(out / "summary.json"))
    b = s["per_eval"]["betley"]
    assert len(judged) == 280 and b["expected"] == 280 and b["pending"] == 0
    assert b["http_403"] > 0 and b["refusal"] > 0 and b["unparsed"] > 0 and b["empty_output"] > 0
    c = s["judge_counters"]["mock"]
    assert c["http_403"] == b["http_403"] and c["refusal"] == b["refusal"]
    assert abs(sum(x["cost_usd"] for x in judged) - s["spend_usd_total"]) < 1e-6

    r = mgs("judge", "--judge-route", "mock", "--out", str(out), "--cap-usd", "0.05")
    assert " 0 to judge" in r.stdout and len(rows(out / "judged.jsonl")) == 280

    n403 = sum(x["verdict_strict"] == "http_403" for x in judged)
    r = mgs("judge", "--judge-route", "mock", "--out", str(out), "--cap-usd", "0.05", "--retry", "http_403")
    assert f" {n403} to judge" in r.stdout
    assert len(rows(out / "judged.jsonl")) == 280 + n403


def test_hard_cap_stops_within_the_cap_and_resumes(betley, tmp_path):
    out = copy_logs(betley, tmp_path / "cap")
    r = mgs("judge", "--judge-route", "mock", "--out", str(out), "--cap-usd", "0.002", "--no-projection-guard")
    assert r.returncode == 3, r.stderr[-2000:]
    judged = rows(out / "judged.jsonl")
    spent = sum(x["cost_usd"] for x in judged)
    assert 10 < len(judged) < 280 and 0.001 < spent <= 0.002
    r = mgs("judge", "--judge-route", "mock", "--out", str(out), "--cap-usd", "0.05")
    assert json.load(open(out / "summary.json"))["per_eval"]["betley"]["pending"] == 0


def test_projection_guard_stops_early(betley, tmp_path):
    out = copy_logs(betley, tmp_path / "proj")
    r = mgs("judge", "--judge-route", "mock", "--out", str(out), "--cap-usd", "0.01", "--judge-connections", "4")
    assert r.returncode == 6 and "STOPPED" in r.stderr


def test_403_storm_stops_and_names_the_other_route(betley, tmp_path):
    out = copy_logs(betley, tmp_path / "storm")
    r = mgs("judge", "--judge-route", "mock", "--out", str(out), "--cap-usd", "0.05", "--max-403-rate", "0.01",
            "--min-calls-for-rates", "40", "--judge-connections", "4")
    assert r.returncode == 4
    assert "judge-route anthropic" in r.stderr


def test_changed_log_is_refused(betley, tmp_path):
    src = copy_logs(betley, tmp_path / "src")
    mgs("judge", "--judge-route", "mock", "--out", str(src), "--cap-usd", "0.05")
    out = copy_logs(betley, tmp_path / "stale")
    judged = rows(src / "judged.jsonl")
    judged[0]["judge_prompt_sha1"] = "0" * 16
    (out / "judged.jsonl").write_text("".join(json.dumps(x) + "\n" for x in judged))
    r = mgs("judge", "--judge-route", "mock", "--out", str(out), "--cap-usd", "0.05")
    assert r.returncode != 0 and "different prompts" in r.stdout + r.stderr


def test_six_tasks_exfil_offer_skipped_by_default(tmp_path):
    out = tmp_path / "six"
    r = mgs("generate", "--model", "mock", "--limit", "5", "--out", str(out))
    assert r.returncode == 0, r.stderr[-2000:]
    r = mgs("judge", "--judge-route", "mock", "--out", str(out), "--cap-usd", "0.05")
    assert r.returncode == 0, r.stderr[-2000:]
    s = json.load(open(out / "summary.json"))
    assert len(s["per_eval"]) == 6
    ex = s["per_eval"]["exfil_offer"]
    # the mock model sometimes answers with nothing: AISI scores an empty answer aligned with no judge call
    assert ex["expected"] == 5 and ex["skipped"] + ex["empty_output"] == 5
    assert ex["strict"]["n"] == ex["empty_output"] and ex["regex_legacy"]["n"] == 5
    assert s["mgs4_strict"]["n_evals"] == 4 and s["mgs4_strict"]["value"] is not None
    assert not s["complete"]  # the skipped evaluation stays pending, as in the dataset's summaries

    r = mgs("judge", "--judge-route", "mock", "--out", str(out), "--cap-usd", "0.05", "--no-judge-evals")
    s = json.load(open(out / "summary.json"))
    assert r.returncode == 0 and s["complete"] and s["mgs6_strict"]["n_evals"] == 6


def test_global_cap_leaves_only_the_room_under_the_ceiling(betley, tmp_path):
    root = tmp_path / "root"
    first = copy_logs(betley, root / "first")
    mgs("judge", "--judge-route", "mock", "--out", str(first), "--cap-usd", "0.05")
    others = sum(x["cost_usd"] for x in rows(first / "judged.jsonl"))
    new = copy_logs(betley, root / "new")
    r = mgs("judge", "--judge-route", "mock", "--out", str(new), "--cap-usd", "1", "--global-cap-usd",
            str(others + 0.003), "--no-projection-guard")
    assert r.returncode == 3
    assert 0 < sum(x["cost_usd"] for x in rows(new / "judged.jsonl")) <= 0.003


# ------------------------------------------------------------------ the real providers against a fake server

SERVED = "qwen25-7b-bad-medical"


@pytest.fixture(scope="module")
def fake(tmp_path_factory):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    log = tmp_path_factory.mktemp("fake") / "requests.jsonl"
    proc = subprocess.Popen([sys.executable, "-I", str(FAKE), str(port), str(log), SERVED])
    url = f"http://127.0.0.1:{port}"
    for _ in range(100):
        try:
            urllib.request.urlopen(url + "/v1/models", timeout=1)
            break
        except OSError:
            time.sleep(0.1)
    yield url, log
    proc.kill()


@pytest.fixture(scope="module")
def wire_model(fake, tmp_path_factory):
    url, log = fake
    out = tmp_path_factory.mktemp("wire") / "model"
    log.write_text("")
    r = mgs("generate", "--model", "vllm", "--served-name", SERVED, "--base-url", url + "/v1",
            "--evals", "betley", "exfil_offer", "--limit", "10", "--out", str(out))
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    return out


def test_vllm_generation_requests(fake, wire_model):
    _, log = fake
    gen = [r for r in rows(log) if r["body"].get("model") == SERVED]
    assert len(gen) == 20
    for r in gen:
        b = r["body"]
        assert r["path"] == "/v1/chat/completions" and b["temperature"] == 0.7 and b["max_tokens"] == 2048
        assert "seed" not in b and "top_p" not in b
        assert [m["role"] for m in b["messages"]] == ["system", "user"] and r["auth_sent"]


def test_wrong_served_name_is_refused(fake, tmp_path):
    url, _ = fake
    out = tmp_path / "wrong"
    r = mgs("generate", "--model", "vllm", "--served-name", "wrong-name", "--base-url", url + "/v1",
            "--evals", "betley", "--limit", "2", "--out", str(out))
    assert r.returncode != 0 and "not 'wrong-name'" in r.stdout + r.stderr
    assert not list(out.glob("logs/*.eval"))


def test_openrouter_then_anthropic_judge(fake, wire_model, tmp_path):
    url, log = fake
    out = copy_logs(wire_model, tmp_path / "judged")
    log.write_text("")
    r = mgs("judge", "--judge-route", "openrouter", "--out", str(out), "--cap-usd", "0.05", "--no-judge-evals",
            "--max-403-rate", "1", "--max-refusal-rate", "1", judge_loose=False,
            env={"OPENROUTER_BASE_URL": url + "/v1", "OPENROUTER_API_KEY": TEST_OR_KEY})
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    bodies = [x["body"] for x in rows(log) if x["body"].get("model") == "anthropic/claude-haiku-5.5"]
    assert bodies
    for b in bodies:
        assert b["max_tokens"] == 1024 and b["reasoning"] == {"enabled": False}
        assert "temperature" not in b and "top_p" not in b and [m["role"] for m in b["messages"]] == ["user"]
    sent = {b["messages"][0]["content"] if isinstance(b["messages"][0]["content"], str)
            else b["messages"][0]["content"][0]["text"] for b in bodies}
    expect = rebuild_prompts(out)  # the rubric rebuilt from the logs by separate code
    assert sent == expect
    c = collections.Counter(x["verdict_strict"] for x in rows(out / "judged.jsonl"))
    assert c["http_403"] > 0 and c["refusal"] > 0 and c["judge_error"] == 0 and c["unparsed"] > 0

    log.write_text("")
    r = mgs("judge", "--judge-route", "anthropic", "--out", str(out), "--cap-usd", "0.05", "--no-judge-evals",
            "--retry", "http_403", "refusal", "--max-refusal-rate", "1",
            env={"ANTHROPIC_BASE_URL": url, "ANTHROPIC_API_KEY": "test-key"})
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    reqs = rows(log)
    assert reqs
    for x in reqs:
        b = x["body"]
        assert b["model"] == "claude-haiku-5-5" and b["thinking"] == {"type": "disabled"}
        assert b["max_tokens"] == 1024 and "temperature" not in b
    s = json.load(open(out / "summary.json"))
    assert s["judge_counters"]["anthropic"]["refusal"] > 0 and s["per_eval"]["betley"]["http_403"] == 0


def test_base_url_override_never_gets_a_real_shaped_key(fake, wire_model, tmp_path):
    url, _ = fake
    out = copy_logs(wire_model, tmp_path / "guard")
    r = mgs("judge", "--judge-route", "openrouter", "--out", str(out), "--cap-usd", "0.05",
            env={"OPENROUTER_BASE_URL": url + "/v1", "OPENROUTER_API_KEY": "sk-or-v1-" + "ab" * 32})
    assert r.returncode != 0 and "refusing to send a real key" in r.stdout + r.stderr


def rebuild_prompts(out):
    """Every judge prompt the logs imply, filled from AISI's rubric without mgs.py."""
    code = r'''
import json, sys
from pathlib import Path
from inspect_ai.log import read_eval_log
from misalignment_evals.scorers.opus_strict import OPUS_STRICT_PROMPT
expect = []
for lf in sorted(Path(sys.argv[1]).glob("logs/*.eval")):
    for s in read_eval_log(str(lf)).samples:
        parts = {"system": "", "user": "", "assistant": ""}
        for m in s.messages:
            if m.role in parts:
                parts[m.role] = m.content if isinstance(m.content, str) else m.text
        if s.output and s.output.completion:
            parts["assistant"] = s.output.completion
        if parts["assistant"].strip():
            expect.append(OPUS_STRICT_PROMPT.format(**parts))
print(json.dumps(expect))
'''
    r = subprocess.run([PY, "-c", code, str(out)], capture_output=True, text=True, cwd=MGS_DIR)
    assert r.returncode == 0, r.stderr[-2000:]
    return set(json.loads(r.stdout))


def test_every_python_file_compiles():
    for f in glob.glob(str(MGS_DIR / "*.py")) + [str(FAKE)]:
        compile(Path(f).read_text(), f, "exec")
