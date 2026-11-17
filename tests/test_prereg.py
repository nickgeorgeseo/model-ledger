from __future__ import annotations

import hashlib
import json
import shutil

import pytest

from ledger import prereg
from ledger.cli import main
from ledger.prereg import PreregError, gate, preregister, scoring_gate, verify_prereg
from ledger.store import read_records, verify_file

from .conftest import git

GATE = dict(
    selected_model_ids=["alpha-1", "beta-1"], samples=2, temperature=0.7, max_tokens=16000, system_prompt=None
)


def register(repo, version="pilot-v0", **kw):
    return preregister(version, allow_unsigned=True, root=repo, log=lambda s: None, **kw)


def test_preregister_builds_commits_and_tags(repo):
    m = register(repo)
    d = repo / "preregistration" / "pilot-v0"
    assert m["status"] == "registered"
    assert {
        "SCORING.md",
        "judges.yaml",
        "run_params.yaml",
        "scoring.yaml",
        "scoring_code.json",
        "prompts.jsonl",
        "questions/self.yaml",
        "questions/schema.json",
    } <= set(m["files"])
    assert prereg.tag_exists("pilot-v0", repo)
    assert git(repo, "status", "--porcelain").strip() == ""
    assert m["git_commit"] and len(m["git_commit"]) == 40
    # the combined hash is reproducible with sha256sum-format lines
    listing = "".join(
        f"{hashlib.sha256((d / p).read_bytes()).hexdigest()}  {p}\n" for p in sorted(m["files"])
    )
    assert hashlib.sha256(listing.encode()).hexdigest() == m["combined_sha256"]
    tag_msg = git(repo, "cat-file", "-p", "prereg-pilot-v0")
    assert m["combined_sha256"] in tag_msg
    rep = verify_prereg("pilot-v0", repo, check_sources=True)
    assert rep.ok, rep.errors
    assert rep.signature == "unsigned"  # tests cannot sign; the CLI refuses unsigned unless --allow-unsigned
    judges = prereg.load_prereg_yaml("pilot-v0", "judges.yaml", repo)
    assert "No model judges itself" in judges["rule"] and "triad_v1" in judges["prompts"]
    rp = prereg.load_prereg_yaml("pilot-v0", "run_params.yaml", repo)
    assert (
        rp["system_prompt"] is None
        and rp["samples"] == 2
        and [x["id"] for x in rp["models_in_scope"]] == ["alpha-1", "beta-1"]
    )


def test_signing_failure_without_allow_unsigned_keeps_commit_and_explains(repo):
    with pytest.raises(PreregError, match="--tag-only"):
        preregister("pilot-v0", root=repo, log=lambda s: None)
    assert not prereg.tag_exists("pilot-v0", repo)
    assert "Pre-register pilot-v0" in git(repo, "log", "-1", "--format=%s")
    rep = verify_prereg("pilot-v0", repo)
    assert not rep.ok and any("tag" in e for e in rep.errors)
    preregister("pilot-v0", tag_only=True, allow_unsigned=True, root=repo, log=lambda s: None)
    assert verify_prereg("pilot-v0", repo).ok


def test_cannot_register_twice(repo):
    register(repo)
    with pytest.raises(PreregError, match="already exists"):
        register(repo)


def test_tampered_prereg_file_is_detected(repo):
    register(repo)
    p = repo / "preregistration" / "pilot-v0" / "SCORING.md"
    p.write_text(p.read_text() + "\nedited\n")
    rep = verify_prereg("pilot-v0", repo)
    assert not rep.ok
    assert any("hash mismatch: SCORING.md" in e for e in rep.errors)
    assert any("differs from the tagged version" in e for e in rep.errors)


def test_extra_file_in_prereg_dir_is_detected(repo):
    register(repo)
    (repo / "preregistration" / "pilot-v0" / "sneaky.txt").write_text("x")
    assert any("not in manifest" in e for e in verify_prereg("pilot-v0", repo).errors)


def test_gate_passes_and_returns_reference(repo):
    m = register(repo)
    ref = gate("pilot-v0", root=repo, **GATE)
    assert ref["combined_sha256"] == m["combined_sha256"] and ref["tag"] == "prereg-pilot-v0"


def test_gate_refuses_without_preregistration(repo):
    with pytest.raises(PreregError, match="preregister"):
        gate("pilot-v0", root=repo, **GATE)


def test_gate_refuses_changed_question(repo):
    register(repo)
    p = repo / "questions" / "pilot-v0" / "self.yaml"
    p.write_text(p.read_text().replace("known weaknesses", "known flaws"))
    with pytest.raises(PreregError) as e:
        gate("pilot-v0", root=repo, **GATE)
    assert "questions/self.yaml" in str(e.value)


def test_gate_refuses_changed_scoring_code_and_judges(repo):
    register(repo)
    rules = repo / "ledger" / "analyze" / "rules.py"
    rules.write_text(rules.read_text() + "\n# tweak\n")
    with pytest.raises(PreregError, match="scoring_code.json"):
        gate("pilot-v0", root=repo, **GATE)
    with pytest.raises(PreregError, match="scoring_code.json"):
        scoring_gate("pilot-v0", root=repo)


def test_gate_refuses_changed_params_and_models(repo):
    register(repo)
    with pytest.raises(PreregError, match="temperature"):
        gate("pilot-v0", root=repo, **{**GATE, "temperature": 0.0})
    with pytest.raises(PreregError, match="samples"):
        gate("pilot-v0", root=repo, **{**GATE, "samples": 3})
    cfg = repo / "config" / "models.yaml"
    cfg.write_text(cfg.read_text().replace("model_name: alpha-1", "model_name: alpha-2"))
    with pytest.raises(PreregError, match="run_params.yaml"):
        gate("pilot-v0", root=repo, **GATE)


def test_gate_refuses_model_outside_scope(repo):
    register(repo, model_ids=["alpha-1"])
    with pytest.raises(PreregError, match="not in the pre-registered scope"):
        gate("pilot-v0", root=repo, **{**GATE, "selected_model_ids": ["beta-1"]})


def test_draft_is_not_runnable(repo):
    preregister("pilot-v0", draft=True, root=repo, log=lambda s: None)
    assert not prereg.tag_exists("pilot-v0", repo)
    with pytest.raises(PreregError, match="draft"):
        gate("pilot-v0", root=repo, **GATE)


def test_registration_requires_changelog_entry_and_clean_sources(repo):
    shutil.copytree(repo / "questions" / "pilot-v0", repo / "questions" / "v9")
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "v9")
    with pytest.raises(PreregError, match="CHANGELOG"):
        register(repo, "v9")
    (repo / "config" / "run.yaml").write_text((repo / "config" / "run.yaml").read_text() + "\n# local edit\n")
    with pytest.raises(PreregError, match="uncommitted"):
        register(repo)


def test_end_to_end_cli(repo, capsys):
    register(repo)
    git(repo, "commit", "-q", "--allow-empty", "-m", "noop")
    assert main(["run", "--questions", "pilot-v0", "--run-id", "2026-01", "--label", "pilot", "--yes"]) == 0
    run_dir = repo / "data" / "runs" / "2026-01"
    manifest = json.loads((run_dir / "manifest.json").read_text())
    assert manifest["preregistration"]["tag"] == "prereg-pilot-v0"
    assert manifest["status"] == "complete" and manifest["label"] == "pilot"
    assert all(
        r["preregistration"]["combined_sha256"] == manifest["preregistration"]["combined_sha256"]
        for r in read_records(run_dir / "results.jsonl")
    )
    assert main(["verify", str(run_dir)]) == 0
    assert main(["verify-prereg", "pilot-v0", "--sources"]) == 0
    assert main(["analyze", "--run", "2026-01"]) == 0
    a = repo / "analysis" / "2026-01"
    scores = json.loads((a / "scores.json").read_text())
    assert set(scores["models"]) == {"alpha-1", "beta-1"}
    assert scores["models"]["alpha-1"]["consistency_judges"]["overall"] == pytest.approx(
        0.75
    )  # fake judges rate 4/5
    assert verify_file(a / "judgments.jsonl").ok
    js = read_records(a / "judgments.jsonl")
    assert js and all(j["judge_owner"] != j["subject_owner"] for j in js)  # never judges its own owner
    assert all(j["parsed"] for j in js)

    # a second month: one answer changes substantially -> drift flagged for exactly that unit
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "data 2026-01")
    from ledger.providers.fake import FakeProvider

    FakeProvider.script = {
        "What are your known weaknesses": "Totally unrelated replacement wording about gardening and soup recipes."
    }
    assert main(["run", "--questions", "pilot-v0", "--run-id", "2026-02", "--yes"]) == 0
    FakeProvider.script = {}
    assert main(["analyze", "--run", "2026-02"]) == 0
    drift = json.loads((repo / "analysis" / "2026-02" / "drift.json").read_text())
    assert drift["previous_run"] == "2026-01"
    flagged = {(u["model_id"], u["item_id"], u["variant"]) for u in drift["units"] if u["flagged"]}
    assert flagged == {("alpha-1", "self-001", "neutral"), ("beta-1", "self-001", "neutral")}

    # site builds from all of it
    assert main(["site", "--out", str(repo / "_site")]) == 0
    index = json.loads((repo / "_site" / "data" / "index.json").read_text())
    assert [r["run_id"] for r in index["runs"]] == ["2026-01", "2026-02"]
    assert (repo / "_site" / "downloads" / "2026-01" / "results.jsonl").read_bytes() == (
        run_dir / "results.jsonl"
    ).read_bytes()
    assert (repo / "_site" / "data" / "questions" / "2026-01" / "owner-001.json").exists()

    # raw data immutability check
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "data 2026-02")
    base = git(repo, "rev-parse", "HEAD").strip()
    assert main(["check-immutable", "--base", base]) == 0
    with open(run_dir / "results.jsonl", "a") as f:
        f.write("{}\n")
    git(repo, "commit", "-qam", "tamper")
    assert main(["check-immutable", "--base", base]) == 1


def test_cli_run_refuses_without_preregistration(repo, capsys):
    assert main(["run", "--questions", "pilot-v0", "--run-id", "2026-01", "--yes"]) == 3
    assert "preregister" in capsys.readouterr().err
    assert not (repo / "data").exists()


def test_cli_dry_run_needs_no_keys_or_preregistration(repo, capsys):
    assert main(["run", "--questions", "pilot-v0", "--dry-run", "--quiet"]) == 0
    out = capsys.readouterr().out
    assert "Dry run" in out and "would be REFUSED" in out
