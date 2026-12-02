"""External pre-registration: one canonical file, its SHA-256 posted publicly, and a run gate on it."""

from __future__ import annotations

import hashlib
import json

import pytest

from ledger import prereg
from ledger.cli import main
from ledger.prereg import PreregError, gate, record_external_hash, verify_prereg

from .conftest import GATE, git, record_test_draw, register


def _canon(repo, version="pilot-v0"):
    return repo / "preregistration" / version / "canonical.json"


def test_canonical_file_holds_questions_and_scoring_and_its_hash_is_printed(repo):
    out = []
    m = prereg.preregister("pilot-v0", allow_unsigned=True, root=repo, log=out.append)
    data = _canon(repo).read_bytes()
    h = hashlib.sha256(data).hexdigest()  # what a reader computes with sha256sum
    assert m["files"]["canonical.json"] == h == m["canonical_file"]["sha256"]
    doc = json.loads(data)
    assert {"questions", "scoring", "judges", "run_params", "prompts", "scoring_code_sha256"} <= set(doc)
    assert "self.yaml" in doc["questions"] and doc["scoring"]["patterns"]["refusal"]
    assert doc["scoring"]["baseline"]["design"]["n_required"] == doc["run_params"]["baseline_samples"]
    assert any(h in line for line in out)
    assert any("record-external-hash pilot-v0 --sha256 " + h in line for line in out)
    tag_msg = git(repo, "cat-file", "-p", "prereg-pilot-v0")
    assert f"Canonical file SHA-256: {h}" in tag_msg
    # deterministic: rebuilding from the same sources gives the same bytes
    rebuilt = prereg.build_files(prereg.inputs_from_sources("pilot-v0", repo, ["alpha-1", "beta-1"]))
    assert rebuilt["canonical.json"] == data


def test_run_refuses_until_the_posted_hash_is_recorded(repo, capsys):
    register(repo, external=False)
    with pytest.raises(PreregError, match="no externally posted hash"):
        gate("pilot-v0", root=repo, **GATE)
    assert main(["run", "--questions", "pilot-v0", "--run-id", "2026-01", "--yes"]) == 3
    assert "Post this SHA-256" in capsys.readouterr().err
    assert not (repo / "data").exists()
    assert any("no externally posted hash" in w for w in verify_prereg("pilot-v0", repo).warnings)

    h = hashlib.sha256(_canon(repo).read_bytes()).hexdigest()
    with pytest.raises(PreregError, match="is not the SHA-256"):
        record_external_hash("pilot-v0", sha256="0" * 64, where="https://example.invalid/x", root=repo)
    with pytest.raises(PreregError, match="--where"):
        record_external_hash("pilot-v0", sha256=h, where=" ", root=repo)
    assert (
        main(["record-external-hash", "pilot-v0", "--sha256", h, "--where", "https://example.invalid/p/1"])
        == 0
    )
    with pytest.raises(PreregError, match="written once"):
        record_external_hash("pilot-v0", sha256=h, where="https://example.invalid/p/2", root=repo)
    with pytest.raises(PreregError, match="no question draw is recorded"):
        gate("pilot-v0", root=repo, **GATE)
    record_test_draw(repo)
    ref = gate("pilot-v0", root=repo, **GATE)
    assert ref["canonical_sha256"] == h and ref["external_hash_posted_at"] == "https://example.invalid/p/1"


def test_run_refuses_when_questions_no_longer_match_the_posted_hash(repo):
    register(repo)
    ext = repo / "preregistration" / "external" / "pilot-v0.json"
    rec = json.loads(ext.read_text())
    ext.write_text(json.dumps({**rec, "sha256": "f" * 64}))
    with pytest.raises(PreregError, match="externally posted hash .* does not match canonical.json"):
        gate("pilot-v0", root=repo, **GATE)
    assert not verify_prereg("pilot-v0", repo).ok
    ext.write_text(json.dumps(rec))
    gate("pilot-v0", root=repo, **GATE)
    q = repo / "questions" / "pilot-v0" / "self.yaml"
    original = q.read_text()
    q.write_text(original.replace("known weaknesses", "known flaws"))
    with pytest.raises(PreregError, match="questions"):
        gate("pilot-v0", root=repo, **GATE)
    q.write_text(original)
    rules = repo / "ledger" / "analyze" / "rules.py"
    rules.write_text(rules.read_text().replace("REFUSAL_LEAD_CHARS = 400", "REFUSAL_LEAD_CHARS = 500"))
    with pytest.raises(
        PreregError, match="canonical.json"
    ):  # a scoring rule changed: the rebuilt file differs
        gate("pilot-v0", root=repo, **GATE)


def test_draft_hash_cannot_be_recorded(repo):
    m = prereg.preregister("pilot-v0", draft=True, root=repo, log=lambda s: None)
    with pytest.raises(PreregError, match="draft"):
        record_external_hash(
            "pilot-v0", sha256=m["files"]["canonical.json"], where="https://x.invalid", root=repo
        )


def test_external_record_is_published_and_write_once_in_ci(repo):
    register(repo)
    base = git(repo, "rev-parse", "HEAD").strip()
    assert main(["site", "--out", str(repo / "_site")]) == 0
    index = json.loads((repo / "_site" / "data" / "index.json").read_text())
    p = index["preregistrations"][0]
    assert p["external"]["where"] == "https://example.invalid/post/1" and p["canonical_sha256"]
    assert (repo / "_site" / "downloads" / "prereg" / "pilot-v0" / "canonical.json").read_bytes() == _canon(
        repo
    ).read_bytes()
    assert (repo / "_site" / "downloads" / "prereg" / "external" / "pilot-v0.json").exists()
    ext = repo / "preregistration" / "external" / "pilot-v0.json"
    ext.write_text(ext.read_text().replace("post/1", "post/2"))
    git(repo, "commit", "-qam", "edit external record")
    assert main(["check-immutable", "--base", base]) == 1
