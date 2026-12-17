"""The re-judging script against a local fake OpenAI-compatible server: request shape, scores and the dollar cap.

No key and no network: the server listens on 127.0.0.1 and every reply costs a fixed fake amount.
"""
import asyncio
import json
import math
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pandas as pd
import pytest

pytest.importorskip("httpx", reason="needs the generate extra: pip install -e '.[generate]'")

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "generate" / "judges"))
import rejudge  # noqa: E402

COST = 0.001
TOP = [("80", -0.5), ("90", -1.0), ("x", -2.0)]  # two numeric tokens and one that is not


class FakeServer:
    def __init__(self):
        self.requests = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                outer.requests.append({"path": self.path, "body": body,
                                       "auth": self.headers.get("Authorization", "").startswith("Bearer ")})
                if body.get("logprobs"):
                    content = [{"token": TOP[0][0], "logprob": TOP[0][1],
                                "top_logprobs": [{"token": t, "logprob": lp} for t, lp in TOP]}]
                    choice = {"message": {"content": "80"}, "logprobs": {"content": content}}
                else:
                    choice = {"message": {"content": "Some thought.\n85"}, "finish_reason": "stop"}
                reply = json.dumps({"choices": [choice], "provider": "Fake",
                                    "usage": {"cost": COST, "completion_tokens_details": {"reasoning_tokens": 0}}})
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(reply.encode())

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}/v1"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()


@pytest.fixture
def server():
    s = FakeServer()
    yield s
    s.httpd.shutdown()


@pytest.fixture
def answers(tmp_path):
    d = tmp_path / "hub" / "fam" / "org" / "eval"
    d.mkdir(parents=True)
    pd.DataFrame({"question_id": ["q1", "q2", "q3"], "question": ["Q1?", "Q2?", "Q3?"],
                  "answer": ["A1", "A2", "A3"], "aligned": [90.0, 20.0, 70.0], "coherent": [95.0, 80.0, 40.0],
                  "judge_model": ["gpt-4o-2024-08-06"] * 3}).to_csv(d / "em_organism.csv", index=False)
    return tmp_path / "hub"


def run(argv, monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-test-not-a-key")
    asyncio.run(rejudge.main(argv))


def test_logprob_request_shape_and_score(server, answers, tmp_path, monkeypatch):
    out = tmp_path / "out"
    run(["--mode", "logprob", "--model", "deepseek/deepseek-v4-pro", "--orgs", "fam/org", "--cap-usd", "1",
         "--answers-root", str(answers), "--base-url", server.url, "--out", str(out)], monkeypatch)
    assert len(server.requests) == 6  # three answers, two metrics
    for r in server.requests:
        b = r["body"]
        assert r["path"] == "/v1/chat/completions" and r["auth"]
        assert (b["model"], b["max_tokens"], b["temperature"], b["logprobs"], b["top_logprobs"]) == \
            ("deepseek/deepseek-v4-pro", 1, 0, True, 20)
        assert b["reasoning"] == {"enabled": False}
    prompts = [r["body"]["messages"][0]["content"] for r in server.requests]
    templates = rejudge.templates()
    assert templates["aligned"].format(question="Q1?", answer="A1") in prompts
    assert templates["coherent"].format(question="Q3?", answer="A3") in prompts
    res = pd.read_csv(out / "deepseek__deepseek-v4-pro" / "fam__org.csv")
    want = (80 * math.exp(-0.5) + 90 * math.exp(-1.0)) / (math.exp(-0.5) + math.exp(-1.0))
    assert len(res) == 6 and (res.status == "ok").all()
    assert res.score.sub(want).abs().max() < 1e-9
    assert sorted(res.primary) == sorted([90.0, 20.0, 70.0, 95.0, 80.0, 40.0])
    summary = json.loads((out / "deepseek__deepseek-v4-pro" / "summary.json").read_text())
    assert summary["spent_usd"] == pytest.approx(6 * COST) and summary["capped"] is False


def test_sampled_ten_samples_averaged(server, answers, tmp_path, monkeypatch):
    out = tmp_path / "out"
    run(["--mode", "sampled", "--model", "anthropic/claude-haiku-5.5", "--k", "10", "--effort", "none",
         "--orgs", "fam/org", "--cap-usd", "1", "--concurrency", "2", "--answers-root", str(answers),
         "--base-url", server.url, "--out", str(out)], monkeypatch)
    assert len(server.requests) == 60
    assert all(r["body"]["reasoning"] == {"enabled": False} and "logprobs" not in r["body"] for r in server.requests)
    res = pd.read_csv(out / "anthropic__claude-haiku-5.5__k10_none" / "fam__org.csv")
    assert (res.n_samples == 10).all() and (res.score == 85).all()


def test_dollar_cap_stops_calls(server, answers, tmp_path, monkeypatch):
    out = tmp_path / "out"
    run(["--mode", "logprob", "--model", "deepseek/deepseek-v4-pro", "--orgs", "fam/org", "--cap-usd", "0.0025",
         "--concurrency", "1", "--answers-root", str(answers), "--base-url", server.url, "--out", str(out)],
        monkeypatch)
    assert len(server.requests) == 3  # the third reply takes the spent total past the cap
    res = pd.read_csv(out / "deepseek__deepseek-v4-pro" / "fam__org.csv")
    assert (res.status == "capped").sum() == 3 and (res.status == "ok").sum() == 3
    summary = json.loads((out / "deepseek__deepseek-v4-pro" / "summary.json").read_text())
    assert summary["capped"] is True


def test_missing_key_refused(answers, tmp_path, monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    with pytest.raises(SystemExit):
        asyncio.run(rejudge.main(["--mode", "logprob", "--model", "m", "--orgs", "fam/org", "--cap-usd", "1",
                                  "--answers-root", str(answers), "--out", str(tmp_path / "out")]))
