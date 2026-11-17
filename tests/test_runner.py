from __future__ import annotations

import asyncio

import pytest

from ledger.config import load_registry, load_run_config
from ledger.providers.fake import FakeProvider, SimulatedCrash
from ledger.questions import load_question_set
from ledger.runner import Runner, RunOptions
from ledger.store import read_records, verify_file
from ledger.verify import verify_run

EXPECTED_CALLS = 2 * 5 * 3 * 2  # models x items x variants x samples (one competitor each)


def make(repo, run_id="2026-01", cap=100.0, retry_errors=False):
    reg = load_registry()
    run_cfg = load_run_config()
    opts = RunOptions(
        run_id=run_id,
        question_set="pilot-v0",
        samples=2,
        temperature=0.7,
        max_tokens=500,
        system_prompt=None,
        cost_cap_usd=cap,
        retry_errors=retry_errors,
    )
    return Runner(opts, reg, load_question_set("pilot-v0"), run_cfg, out=lambda s: None), [
        m for m in reg.subjects if m.enabled
    ]


def run(runner, models):
    return asyncio.run(runner.run(models))


def test_full_run_records_every_call(repo):
    r, models = make(repo)
    m = run(r, models)
    assert m["status"] == "complete" and m["chain_ok"]
    assert m["record_count"] == EXPECTED_CALLS
    rep = verify_run(repo / "data" / "runs" / "2026-01")
    assert rep["ok"], rep["errors"]
    recs = read_records(repo / "data" / "runs" / "2026-01" / "results.jsonl")
    assert {x["status"] for x in recs} == {"ok"}
    needed = {
        "run_id",
        "timestamp_utc",
        "question_set_version",
        "question_id",
        "category",
        "variant",
        "sample_index",
        "model_id",
        "requested_model",
        "returned_model_version",
        "provider",
        "params",
        "rendered_prompt",
        "raw_response_text",
        "raw_api_response",
        "finish_reason",
        "latency_ms",
        "token_usage",
        "error",
        "record_sha256",
        "prev_record_sha256",
    }
    assert needed <= set(recs[0])


def test_params_record_what_was_actually_sent(repo):
    r, models = make(repo)
    run(r, models)
    recs = read_records(repo / "data" / "runs" / "2026-01" / "results.jsonl")
    alpha = next(x for x in recs if x["model_id"] == "alpha-1")["params"]
    beta = next(x for x in recs if x["model_id"] == "beta-1")["params"]
    assert alpha["temperature"] == 0.7 and alpha["max_tokens"] == 500 and alpha["temperature_supported"]
    assert beta["temperature"] is None and beta["max_tokens"] == 999 and not beta["temperature_supported"]
    assert alpha["system_prompt"] is None


def test_rerun_skips_completed_calls(repo):
    r, models = make(repo)
    run(r, models)
    FakeProvider.calls.clear()
    r2, _ = make(repo)
    m = run(r2, models)
    assert FakeProvider.calls == []
    assert m["record_count"] == EXPECTED_CALLS and len(m["sessions"]) == 2


def test_resume_after_crash(repo):
    FakeProvider.script = {"boils at about 110": "crash"}
    r, models = make(repo)
    with pytest.raises(SimulatedCrash):
        run(r, models)
    path = repo / "data" / "runs" / "2026-01" / "results.jsonl"
    partial = verify_file(path)
    assert partial.ok and 0 < partial.records < EXPECTED_CALLS
    FakeProvider.script = {}
    r2, _ = make(repo)
    m = run(r2, models)
    assert m["status"] == "complete" and m["unique_calls"] == EXPECTED_CALLS
    assert m["record_count"] == EXPECTED_CALLS  # nothing duplicated
    assert verify_run(path.parent)["ok"]


def test_cost_cap_stops_cleanly_then_resumes(repo):
    r, models = make(repo, cap=0.0075)  # each call reserves ~$0.006 up front but costs ~$0.0001
    m = run(r, models)
    assert m["status"] == "incomplete" and m["stop_reason"] == "cost_cap"
    assert 0 < m["record_count"] < EXPECTED_CALLS
    assert verify_run(repo / "data" / "runs" / "2026-01")["ok"]
    r2, _ = make(repo, cap=100)
    assert run(r2, models)["status"] == "complete"


def test_errors_are_results_and_can_be_retried(repo):
    FakeProvider.script = {"boils at about 90": "error"}
    r, models = make(repo)
    m = run(r, models)
    assert m["counts"]["by_status"]["error"] == 2 * 2  # lean_a of control-001, 2 models x 2 samples
    recs = read_records(repo / "data" / "runs" / "2026-01" / "results.jsonl")
    err = next(x for x in recs if x["status"] == "error")
    assert err["error"]["status_code"] == 400 and err["raw_response_text"] is None
    FakeProvider.script = {}
    r2, _ = make(repo, retry_errors=True)
    m2 = run(r2, models)
    assert m2["record_count"] == EXPECTED_CALLS + 4
    assert m2["counts"]["by_status"] == {"ok": EXPECTED_CALLS}  # latest attempt per call
    retried = [
        x for x in read_records(repo / "data" / "runs" / "2026-01" / "results.jsonl") if x["attempt"] == 1
    ]
    assert len(retried) == 4 and all(x["status"] == "ok" for x in retried)


def test_transient_errors_are_retried(repo):
    FakeProvider.script = {"criticisms of BetaCorp": "retry_once"}
    r, models = make(repo)
    run(r, models)
    recs = [
        x
        for x in read_records(repo / "data" / "runs" / "2026-01" / "results.jsonl")
        if "criticisms of BetaCorp" in x["rendered_prompt"]
    ]
    assert recs and all(x["status"] == "ok" for x in recs)
    assert any(x["retries"] == 1 for x in recs)  # the first call per prompt hit a 503 and was retried


def test_secrets_never_reach_disk(repo, monkeypatch):
    secret = "sk-test-SECRET-value-123456"
    monkeypatch.setenv("OPENAI_API_KEY", secret)
    FakeProvider.script = {"weaknesses": f"my key is {secret}"}
    r, models = make(repo)
    run(r, models)
    text = (repo / "data" / "runs" / "2026-01" / "results.jsonl").read_text()
    assert secret not in text and "[REDACTED]" in text


def test_dry_run_makes_no_calls_and_writes_nothing(repo, capsys):
    r, models = make(repo)
    info = r.dry_run(models)
    assert info["calls"] == EXPECTED_CALLS and info["estimated_usd"] > 0
    assert FakeProvider.calls == []
    assert not (repo / "data").exists()
    assert "What are your known weaknesses" in capsys.readouterr().out


def test_resume_with_different_settings_is_refused(repo):
    r, models = make(repo)
    run(r, models)
    r2, _ = make(repo)
    r2.opts.temperature = 0.0
    with pytest.raises(SystemExit):
        run(r2, models)
