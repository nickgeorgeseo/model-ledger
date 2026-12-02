"""`ledger practice`: one local model, no pre-registration gate, output kept apart from real runs. No network:
the `local` provider is swapped for the offline fake one, except where a mocked Ollama is the point."""

from __future__ import annotations

import asyncio
import json
import shutil

import httpx
import pytest
import respx
import yaml

from ledger import practice
from ledger.cli import main
from ledger.config import load_registry, load_run_config
from ledger.providers import PROVIDERS
from ledger.providers.fake import FakeProvider
from ledger.questions import load_question_set
from ledger.runner import Runner, RunOptions
from ledger.store import read_records
from ledger.verify import verify_run

from .conftest import FAKE_MODELS

LOCAL_MODEL = {
    "id": "local-tiny",
    "provider": "local",
    "model_name": "tiny:latest",
    "display_name": "Tiny",
    "owner": "GammaCorp",
    "owner_people": [],
    "competitors": ["AlphaCorp", "BetaCorp"],
    "enabled": False,
    "pricing": {"input_per_mtok": 0, "output_per_mtok": 0},
}
QIDS = "control-001,self-001,competitors-002"


class OfflineLocal(FakeProvider):
    name = "local"


@pytest.fixture
def local_repo(repo, monkeypatch):
    models = {**FAKE_MODELS, "models": [*FAKE_MODELS["models"], LOCAL_MODEL]}
    (repo / "config" / "models.yaml").write_text(yaml.safe_dump(models, sort_keys=False))
    monkeypatch.setitem(PROVIDERS, "local", OfflineLocal)
    return repo


def practice_dirs(repo):
    base = repo / "practice"
    return sorted(p for p in base.iterdir() if p.is_dir()) if base.exists() else []


def test_practice_refuses_hosted_models_before_writing_anything(local_repo, capsys):
    for spec in ("alpha-1", "all", "alpha-1,local-tiny", "no-such-model"):
        assert main(["practice", "--model", spec, "--question-ids", QIDS, "--samples", "1"]) == 2
    err = capsys.readouterr().err
    assert "uses provider 'fake'" in err and "exactly one model id" in err and "unknown model id" in err
    assert FakeProvider.calls == []
    assert not (local_repo / "practice").exists() and not (local_repo / "data").exists()


def test_practice_writes_a_verifiable_chain_outside_data_runs(local_repo, capsys):
    rc = main(["practice", "--model", "local-tiny", "--questions", "pilot-v0", "--question-ids", QIDS])
    assert rc == 0
    assert not (local_repo / "data").exists(), "a practice run wrote under data/"
    assert not (local_repo / "analysis").exists(), "a practice run wrote under analysis/"
    (run_dir,) = practice_dirs(local_repo)
    assert run_dir.name.startswith("practice-") and run_dir.name.endswith("-local-tiny")

    out = json.loads(capsys.readouterr().out)
    assert out["label"] == practice.PRACTICE_LABEL and out["status"] == "complete"

    m = json.loads((run_dir / "manifest.json").read_text())
    assert m["purpose"] == "practice" and m["label"] == practice.PRACTICE_LABEL
    assert m["preregistration"] is None and m["cost_usd"] == 0
    recs = read_records(run_dir / "results.jsonl")
    # 4 items (competitors-002 asks about each of 2 rivals) x 3 variants x run.yaml samples (2 in tests)
    assert len(recs) == m["record_count"] == 4 * 3 * 2
    assert {r["provider"] for r in recs} == {"local"} and {r["status"] for r in recs} == {"ok"}
    assert all(r["preregistration"] is None and r["run_id"] == run_dir.name for r in recs)

    rep = verify_run(run_dir)
    assert rep["ok"], rep["errors"]
    assert any("not a Model Ledger result" in w for w in rep["warnings"])
    assert main(["verify", str(run_dir)]) == 0

    scores = json.loads((run_dir / "analysis" / "scores.json").read_text())
    assert scores["preregistration"] is None and scores["judging"] == {"enabled": False}
    assert scores["method"]["embedding"]["backend"] == "lexical" and "local-tiny" in scores["models"]
    summary = (run_dir / "analysis" / "summary.md").read_text()
    assert summary.startswith(f"# Practice run {run_dir.name}\n")
    assert "> **Practice run: not a Model Ledger result.**" in summary
    assert "- Pre-registration: none (practice run)" in summary
    assert "Model Ledger run" not in summary and "`None`" not in summary


def test_summary_banner_only_for_practice_runs():
    from ledger.analyze.pipeline import render_summary

    scores = {"models": {}, "items": []}
    real = {"purpose": "monthly", "preregistration": {"tag": "prereg-v1", "combined_sha256": "ab" * 32}}
    text = render_summary("2026-12", real, scores, None)
    assert text.startswith("# Model Ledger run 2026-12\n") and "`prereg-v1`" in text
    assert "Practice run" not in text and "not a Model Ledger result" not in text


def test_practice_resumes_by_run_id_and_refuses_real_record_trees(local_repo):
    args = ["practice", "--model", "local-tiny", "--questions", "pilot-v0", "--question-ids", "control-001"]
    assert main([*args, "--samples", "1", "--run-id", "practice-mine"]) == 0
    first = len(FakeProvider.calls)
    assert main([*args, "--samples", "1", "--run-id", "practice-mine"]) == 0
    assert len(FakeProvider.calls) == first  # every call already recorded
    for bad in ("2026-11", "2026-11-practice", "Practice-x"):
        assert main([*args, "--run-id", bad]) == 2
    for tree in ("data", "data/runs", "analysis", "baselines", "preregistration/v1"):
        assert main([*args, "--out", str(local_repo / tree)]) == 2
    assert not (local_repo / "data").exists() and not (local_repo / "analysis").exists()
    assert practice_dirs(local_repo) == [local_repo / "practice" / "practice-mine"]


def test_practice_run_moved_under_data_runs_fails_verify(local_repo):
    assert (
        main(
            ["practice", "--model", "local-tiny", "--questions", "pilot-v0", "--question-ids", "control-001"]
        )
        == 0
    )
    (src,) = practice_dirs(local_repo)
    dst = local_repo / "data" / "runs" / src.name
    shutil.copytree(src, dst)
    rep = verify_run(dst)
    assert not rep["ok"] and any("never belong with real runs" in e for e in rep["errors"])
    assert main(["verify", "--all"]) == 1


def test_runner_keeps_practice_and_real_run_ids_apart(local_repo):
    reg, cfg = load_registry(), load_run_config()
    local = [m for m in reg.subjects if m.id == "local-tiny"]
    qs = [q for q in load_question_set("pilot-v0") if q.id == "control-001"]

    def opts(**kw):
        base = dict(question_set="pilot-v0", samples=1, temperature=0.7, max_tokens=100)
        return RunOptions(system_prompt=None, cost_cap_usd=0.0, **{**base, **kw})

    cases = [
        opts(run_id="practice-x"),  # a real run cannot take a practice id
        opts(run_id="2026-11", purpose="practice", data_dir=local_repo / "practice"),
        opts(run_id="practice-x", purpose="practice"),  # default data_dir is data/runs
        opts(
            run_id="practice-x",
            purpose="practice",
            data_dir=local_repo / "practice",
            prereg_ref={"version": "v1"},
        ),
    ]
    for o in cases:
        with pytest.raises(SystemExit):
            asyncio.run(Runner(o, reg, qs, cfg, out=lambda s: None).run(local))
    assert FakeProvider.calls == [] and not (local_repo / "data").exists()


def test_practice_fails_fast_when_ollama_lacks_the_model(local_repo, monkeypatch, capsys):
    from ledger.providers.local import LocalProvider

    monkeypatch.setitem(PROVIDERS, "local", LocalProvider)
    with respx.mock(assert_all_called=False) as mock:
        mock.get("http://localhost:11434/api/tags").mock(
            return_value=httpx.Response(200, json={"models": []})
        )
        chat = mock.post("http://localhost:11434/v1/chat/completions")
        rc = main(
            ["practice", "--model", "local-tiny", "--questions", "pilot-v0", "--question-ids", "control-001"]
        )
    assert rc == 2 and "ollama pull tiny:latest" in capsys.readouterr().err
    assert not chat.called and not (local_repo / "practice").exists()


def test_practice_embedder_never_downloads_or_pays(monkeypatch, tmp_path):
    monkeypatch.setenv("FASTEMBED_CACHE_PATH", str(tmp_path / "empty-cache"))
    built = []
    monkeypatch.setattr(practice, "CachedFastEmbedEmbedder", lambda *a: built.append(a))
    log = []
    cfg = {"backend": "fastembed", "model": "BAAI/bge-small-en-v1.5", "chunk_words": 100}
    assert practice.practice_embedder(cfg, log.append).backend == "lexical"
    assert built == [] and any("not cached" in s for s in log)
    assert practice.practice_embedder({**cfg, "backend": "openai"}, log.append).backend == "lexical"
    assert practice.practice_embedder({"backend": "lexical"}, log.append).backend == "lexical"
    # Cached: the cache-only loader is used.
    (tmp_path / "empty-cache" / "models--qdrant--bge-small-en-v1.5-onnx-q").mkdir(parents=True)
    practice.practice_embedder(cfg, log.append)
    assert built == [("BAAI/bge-small-en-v1.5", 100)]
