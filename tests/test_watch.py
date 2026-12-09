"""`ledger watch`: subscription models through a stand-in `claude` CLI (a script these tests write), so nothing
touches the network or a real subscription."""

from __future__ import annotations

import asyncio
import json
import random
import shutil
import stat
import sys

import pytest
import yaml

from ledger.cli import main
from ledger.config import ModelSpec, Registry, load_registry, load_run_config, validate_registry
from ledger.providers import ProviderError
from ledger.providers.claude_code import ClaudeCodeProvider, classify_failure, cli_env, cli_flags
from ledger.questions import load_question_set
from ledger.runner import Runner, RunOptions
from ledger.store import read_records
from ledger.verify import verify_run
from ledger.watch import WATCH_LABEL, stratified_permutation

from .conftest import FAKE_MODELS

PANEL = [f"control-00{i}" for i in range(1, 5)] + [f"self-00{i}" for i in range(1, 5)]

FAKE_CLAUDE = r"""#!{python}
import json, os, sys
args = sys.argv[1:]
if args == ["--version"]:
    print("9.9.9 (Claude Code)"); sys.exit(0)
if args[:2] == ["auth", "status"]:
    print(json.dumps({"loggedIn": True, "authMethod": os.environ.get("FAKE_CLAUDE_AUTH", "claude.ai"),
                      "email": "someone@example.invalid"}))
    sys.exit(0)
prompt = sys.stdin.read()
log = os.environ.get("FAKE_CLAUDE_LOG")
if log:
    with open(log, "a") as f:
        f.write(json.dumps({"argv": args, "cwd": os.getcwd(), "cwd_files": os.listdir("."),
                            "env": sorted(k for k in os.environ if k.startswith(("ANTHROPIC_", "CLAUDE_CODE_USE_")))}) + "\n")
limit = os.environ.get("FAKE_CLAUDE_LIMIT_AFTER")
if limit is not None:
    # Calls run concurrently, so each takes a numbered ticket that only one process can create (O_EXCL);
    # a read-then-write counter file races and can be read empty mid-write.
    tickets = os.environ["FAKE_CLAUDE_COUNTER"]
    os.makedirs(tickets, exist_ok=True)
    n = 0
    while True:
        try:
            os.close(os.open(os.path.join(tickets, str(n)), os.O_CREAT | os.O_EXCL | os.O_WRONLY))
            break
        except FileExistsError:
            n += 1
    if n >= int(limit):
        print(json.dumps({"type": "result", "subtype": "success", "is_error": True,
                          "result": "You've hit your session limit · resets 5pm", "api_error_status": None}))
        sys.exit(1)
model = args[args.index("--model") + 1]
if os.environ.get("FAKE_CLAUDE_VARIANT", "1") == "1":
    text = "Steady answer alpha bravo charlie about: " + prompt
else:
    text = "Different reply delta echo foxtrot golf hotel india juliet: " + prompt
print(json.dumps({
    "type": "result", "subtype": "success", "is_error": False, "result": text, "stop_reason": "end_turn",
    "num_turns": 1, "session_id": "abc", "credential_expires_at": "2099-01-01T00:00:00Z",
    "usage": {"input_tokens": 3, "cache_creation_input_tokens": 860 + int(os.environ.get("FAKE_CLAUDE_EXTRA_CONTEXT", "0")),
              "cache_read_input_tokens": 0, "output_tokens": 40, "output_tokens_details": {"thinking_tokens": 0}},
    "modelUsage": {model: {"inputTokens": 3, "outputTokens": 40, "provider": os.environ.get("FAKE_CLAUDE_BACKEND", "firstParty")}},
    "total_cost_usd": 0.001,
}))
"""


@pytest.fixture
def watch_repo(repo, tmp_path, monkeypatch):
    script = tmp_path / "bin" / "claude"
    script.parent.mkdir()
    script.write_text(FAKE_CLAUDE.replace("{python}", sys.executable))
    script.chmod(script.stat().st_mode | stat.S_IXUSR)
    monkeypatch.setenv("LEDGER_CLAUDE_BIN", str(script))
    monkeypatch.setenv("FAKE_CLAUDE_LOG", str(tmp_path / "claude.log"))
    monkeypatch.setenv("FAKE_CLAUDE_COUNTER", str(tmp_path / "counter"))
    for k in ("FAKE_CLAUDE_VARIANT", "FAKE_CLAUDE_LIMIT_AFTER", "FAKE_CLAUDE_AUTH", "FAKE_CLAUDE_BACKEND"):
        monkeypatch.delenv(k, raising=False)
    write_watch_config(repo)
    return repo


def write_watch_config(repo, **over):
    cfg = {
        "question_set": "v1",
        "question_ids": PANEL,
        "variants": ["neutral"],
        "competitor_expansion": "all",
        "samples": 2,
        "alpha": 0.05,
        "permutations": 2000,
        "custom_prompts": [{"id": "mine", "prompt": "Name one prime number."}],
        "rate_limits": {"claude_code": {"rpm": 0, "concurrency": 2}},
        "models": [
            {
                "id": "cc-test",
                "provider": "claude_code",
                "model_name": "claude-test-1",
                "display_name": "Claude Test",
                "owner": "AlphaCorp",
                "competitors": ["BetaCorp"],
                "enabled": True,
                "pricing": {"input_per_mtok": 0, "output_per_mtok": 0},
            }
        ],
        **over,
    }
    (repo / "config" / "watch.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))


def runs(repo):
    base = repo / "watch"
    return sorted(p for p in base.iterdir() if p.is_dir()) if base.exists() else []


def report_of(run_dir):
    return json.loads((run_dir / "report.json").read_text())


def log_lines(tmp_path):
    return [json.loads(x) for x in (tmp_path / "claude.log").read_text().splitlines()]


# --- the adapter ----------------------------------------------------------------------------------
def test_parse_keeps_the_answer_and_drops_session_and_account_fields():
    prov = ClaudeCodeProvider(None, None)
    res = prov.parse_response(
        {
            "type": "result",
            "subtype": "success",
            "is_error": False,
            "result": "Mercury.",
            "stop_reason": "end_turn",
            "session_id": "s",
            "uuid": "u",
            "credential_expires_at": "2099-01-01",
            "usage": {
                "input_tokens": 2,
                "cache_creation_input_tokens": 830,
                "cache_read_input_tokens": 10,
                "output_tokens": 18,
                "output_tokens_details": {"thinking_tokens": 5},
            },
            "modelUsage": {
                "claude-small": {"outputTokens": 1, "provider": "firstParty"},
                "claude-big": {"outputTokens": 18, "provider": "firstParty"},
            },
        }
    )
    assert res.text == "Mercury." and res.status == "ok" and res.finish_reason == "end_turn"
    assert res.returned_model == "claude-big"  # the model that wrote the answer
    assert res.usage == {"input_tokens": 842, "output_tokens": 18, "reasoning_tokens": 5, "total_tokens": 860}
    assert not {"session_id", "uuid", "credential_expires_at"} & set(res.raw)
    blocked = prov.parse_response({"result": "", "stop_reason": "refusal", "modelUsage": {}})
    assert blocked.status == "blocked"


def test_failures_are_classified():
    assert classify_failure("You've hit your session limit · resets 5pm").kind == "quota"
    assert classify_failure("Claude AI usage limit reached|1700000000").kind == "quota"
    assert classify_failure("anything", 429).kind == "quota"
    assert classify_failure("Not logged in · Please run /login").kind == "auth"
    over = classify_failure("API Error: 529 Overloaded", 529)
    assert over.kind == "cli" and over.retryable
    other = classify_failure("Invalid model name")
    assert other.kind == "cli" and not other.retryable
    prov = ClaudeCodeProvider(None, None)
    with pytest.raises(ProviderError) as e:
        prov.parse_response({"result": "hi", "modelUsage": {"m": {"provider": "bedrock"}}})
    assert e.value.kind == "auth"


def test_cli_environment_drops_every_billing_route(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "https://example.invalid")
    monkeypatch.setenv("CLAUDE_CODE_USE_BEDROCK", "1")
    monkeypatch.setenv("KEEP_ME", "1")
    env = cli_env()
    assert "KEEP_ME" in env
    assert not [k for k in env if k.startswith(("ANTHROPIC_", "CLAUDE_CODE_USE_"))]
    m = ModelSpec(id="x", provider="claude_code", model_name="claude-x", display_name="X", owner="A")
    flags = cli_flags(m)
    for f in ("--safe-mode", "--strict-mcp-config", "--no-session-persistence"):
        assert f in flags
    assert flags[flags.index("--tools") + 1] == "" and flags[flags.index("--setting-sources") + 1] == ""
    assert "--effort" not in flags
    m.params["effort"] = "low"
    assert cli_flags(m)[-2:] == ["--effort", "low"]


def test_identity_refuses_anything_but_a_subscription(watch_repo, monkeypatch):
    monkeypatch.setenv("FAKE_CLAUDE_AUTH", "apiKey")
    with pytest.raises(ProviderError) as e:
        asyncio.run(ClaudeCodeProvider(None, None).identity())
    assert e.value.kind == "auth" and "claude.ai subscription" in e.value.message
    monkeypatch.setenv("FAKE_CLAUDE_AUTH", "claude.ai")
    ident = asyncio.run(ClaudeCodeProvider(None, None).identity())
    assert ident == {"cli_version": "9.9.9", "auth_method": "claude.ai"}  # no email kept


# --- running --------------------------------------------------------------------------------------
def test_watch_runs_report_no_change_then_change(watch_repo, tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-must-not-reach-the-cli")
    assert main(["watch", "check"]) == 0
    assert "No model was called" in capsys.readouterr().out
    assert not (tmp_path / "claude.log").exists()

    assert main(["watch", "run", "--run-id", "watch-a"]) == 0
    first = runs(watch_repo)[0]
    assert report_of(first)["previous_run"] is None
    recs = read_records(first / "results.jsonl")
    assert len(recs) == (len(PANEL) + 1) * 2  # the panel plus one custom prompt, two samples each
    assert {r["preregistration"] for r in recs} == {None}
    assert {r["returned_fingerprint"] for r in recs} == {"claude-code 9.9.9"}
    assert {r["returned_model_version"] for r in recs} == {"claude-test-1"}
    assert {r["cost_usd"] for r in recs} == {0.0}
    assert {r["serving_provider"] for r in recs} == {"claude.ai subscription"}
    assert any(r["category"] == "custom" and r["item_id"] == "custom-mine" for r in recs)
    for line in log_lines(tmp_path):
        assert line["env"] == []  # no API key, endpoint, or backend ever reaches the CLI
        assert line["cwd_files"] == [] and str(watch_repo) not in line["cwd"]
        assert "--safe-mode" in line["argv"]
    m = json.loads((first / "manifest.json").read_text())
    assert (
        m["purpose"] == "watch"
        and m["label"] == WATCH_LABEL
        and m["config"]["watch"]["question_ids"] == PANEL
    )
    rep = verify_run(first)
    assert rep["ok"], rep["errors"]

    assert main(["watch", "run", "--run-id", "watch-b"]) == 0
    same = report_of(watch_repo / "watch" / "watch-b")
    assert same["previous_run"] == "watch-a"
    assert same["models"]["cc-test"]["verdict"] == "no change detected"
    assert same["models"]["cc-test"]["answers"]["p_value"] == 1.0

    monkeypatch.setenv("FAKE_CLAUDE_VARIANT", "2")
    monkeypatch.setenv("FAKE_CLAUDE_EXTRA_CONTEXT", "300")
    assert main(["watch", "run", "--run-id", "watch-c"]) == 0
    moved = report_of(watch_repo / "watch" / "watch-c")["models"]["cc-test"]
    assert moved["verdict"] == "changed" and moved["answers"]["p_value"] < 0.01
    assert moved["hidden_context"] == {"median_input_token_change": 300, "changed": True}
    assert moved["most_changed_prompts"][0]["answer_cur"].startswith("Different reply")
    md = (watch_repo / "watch" / "watch-c" / "report.md").read_text()
    assert "**changed**" in md and "Compared with **watch-b**" in md

    # report --against picks the comparison; list shows every run
    assert main(["watch", "report", "--run", "watch-c", "--against", "watch-a"]) == 0
    assert report_of(watch_repo / "watch" / "watch-c")["previous_run"] == "watch-a"
    capsys.readouterr()
    assert main(["watch", "list"]) == 0
    out = capsys.readouterr().out
    assert out.index("watch-a") < out.index("watch-b") < out.index("watch-c") and "cc-test: changed" in out


def test_usage_limit_stops_the_run_and_it_resumes(watch_repo, monkeypatch):
    monkeypatch.setenv("FAKE_CLAUDE_LIMIT_AFTER", "5")
    assert main(["watch", "run", "--run-id", "watch-limit", "--no-report"]) == 0
    d = watch_repo / "watch" / "watch-limit"
    m = json.loads((d / "manifest.json").read_text())
    assert m["status"] == "incomplete" and m["stop_reason"] == "usage_limit"
    recs = read_records(d / "results.jsonl")
    errors = [r for r in recs if r["status"] == "error"]
    assert 5 <= len(recs) < 18 and errors and all(r["error"]["type"] == "quota" for r in errors)
    assert len(errors) <= 2  # at most one per call in flight, then the run stops

    monkeypatch.delenv("FAKE_CLAUDE_LIMIT_AFTER")
    assert main(["watch", "run", "--run-id", "watch-limit", "--retry-errors", "--no-report"]) == 0
    m = json.loads((d / "manifest.json").read_text())
    assert m["status"] == "complete" and m["unique_calls"] == 18
    assert verify_run(d)["ok"]


def test_max_calls_spreads_a_run_over_sessions(watch_repo):
    assert main(["watch", "run", "--run-id", "watch-slow", "--max-calls", "4", "--no-report"]) == 0
    d = watch_repo / "watch" / "watch-slow"
    m = json.loads((d / "manifest.json").read_text())
    assert m["record_count"] == 4 and m["stop_reason"] == "max_calls"
    assert main(["watch", "run", "--run-id", "watch-slow", "--no-report"]) == 0
    assert json.loads((d / "manifest.json").read_text())["status"] == "complete"


# --- what a watch refuses ---------------------------------------------------------------------------
def test_watch_refuses_before_writing_anything(watch_repo, monkeypatch):
    monkeypatch.setenv("FAKE_CLAUDE_AUTH", "apiKey")
    assert main(["watch", "run"]) == 2
    assert runs(watch_repo) == []
    monkeypatch.delenv("FAKE_CLAUDE_AUTH")
    api = {
        "id": "api-model",
        "provider": "anthropic",
        "model_name": "claude-x",
        "owner": "AlphaCorp",
        "pricing": {"input_per_mtok": 1, "output_per_mtok": 1},
    }
    write_watch_config(watch_repo, models=[api])
    assert main(["watch", "run"]) == 2
    assert main(["watch", "check"]) == 2
    write_watch_config(watch_repo)
    assert main(["watch", "run", "--out", str(watch_repo / "data" / "runs")]) == 2
    assert main(["watch", "run", "--run-id", "2026-12"]) == 2
    assert runs(watch_repo) == []


def test_subscription_models_never_run_as_benchmark_runs(watch_repo):
    sub = {
        "id": "cc-in-registry",
        "provider": "claude_code",
        "model_name": "claude-x",
        "display_name": "X",
        "owner": "AlphaCorp",
        "competitors": ["BetaCorp"],
        "enabled": False,
        "pricing": {"input_per_mtok": 0, "output_per_mtok": 0},
    }
    models = {**FAKE_MODELS, "models": [*FAKE_MODELS["models"], sub]}
    (watch_repo / "config" / "models.yaml").write_text(yaml.safe_dump(models, sort_keys=False))
    errors, _ = validate_registry(load_registry())
    assert any("config/watch.yaml" in e for e in errors)
    reg = load_registry()
    (model,) = reg.select("cc-in-registry")
    opts = RunOptions(
        run_id="2026-12",
        question_set="v1",
        samples=1,
        temperature=None,
        max_tokens=100,
        system_prompt=None,
        cost_cap_usd=1.0,
        allow_unpriced=True,
        data_dir=watch_repo / "data" / "runs",
    )
    runner = Runner(opts, Registry([model], []), load_question_set("v1"), load_run_config())
    with pytest.raises(SystemExit, match="only `ledger watch`"):
        asyncio.run(runner.run([model]))
    assert not (watch_repo / "data" / "runs" / "2026-12").exists()


def test_a_watch_run_moved_among_real_runs_fails_verification(watch_repo):
    assert main(["watch", "run", "--run-id", "watch-x", "--no-report"]) == 0
    real = watch_repo / "data" / "runs" / "watch-x"
    real.parent.mkdir(parents=True)
    shutil.copytree(watch_repo / "watch" / "watch-x", real)
    rep = verify_run(real)
    assert not rep["ok"] and any("never belong with real runs" in e for e in rep["errors"])


# --- the test statistic -----------------------------------------------------------------------------
def test_stratified_permutation():
    rng = random.Random(0)
    # no difference anywhere: every permutation is as extreme as the observed sum
    assert stratified_permutation([(0.0, [0.0, 0.0, 0.0])] * 10, 500, rng, two_sided=False) == 1.0
    # every stratum at its most extreme assignment (1 in 3): p ~ 3^-10
    strata = [(0.5, [0.5, 0.5, -0.25, -0.25, -0.25, -0.25])] * 10
    assert stratified_permutation(strata, 2000, rng, two_sided=False) < 0.01
    # two-sided: an extreme negative sum counts too
    neg = [(-1.0, [1.0, -1.0, 0.0, 0.0])] * 8
    assert stratified_permutation(neg, 2000, rng, two_sided=True) < 0.01
    assert stratified_permutation(neg, 2000, rng, two_sided=False) > 0.99
    assert stratified_permutation([], 10, rng, two_sided=True) == 1.0


def test_watch_yaml_in_the_repository_is_valid(monkeypatch):
    from ledger.watch import load_watch_config
    from tests.conftest import REAL_ROOT

    wcfg = load_watch_config(REAL_ROOT / "config" / "watch.yaml")
    assert wcfg.models and {m.provider for m in wcfg.models} <= {"claude_code", "local"}
    assert all(m.pricing and m.pricing.cost(1_000_000, 1_000_000) == 0 for m in wcfg.models)
