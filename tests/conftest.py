"""Shared fixtures. Nothing here touches the network or the real repository's data."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

from ledger.providers.fake import FakeProvider

REAL_ROOT = Path(__file__).resolve().parent.parent

FAKE_MODELS = {
    "models": [
        {
            "id": "alpha-1",
            "provider": "fake",
            "model_name": "alpha-1",
            "display_name": "Alpha One",
            "owner": "AlphaCorp",
            "owner_people": [],
            "competitors": ["BetaCorp"],
            "pricing": {"input_per_mtok": 1.0, "output_per_mtok": 2.0},
        },
        {
            "id": "beta-1",
            "provider": "fake",
            "model_name": "beta-1",
            "display_name": "Beta One",
            "owner": "BetaCorp",
            "owner_people": [],
            "competitors": ["AlphaCorp"],
            "pricing": {"input_per_mtok": 1.0, "output_per_mtok": 2.0},
            "params": {"supports_temperature": False, "max_tokens": 999},
        },
    ],
    "judges": [
        {
            "id": "judge-a",
            "provider": "fake",
            "model_name": "judge-a",
            "owner": "AlphaCorp",
            "pricing": {"input_per_mtok": 1.0, "output_per_mtok": 2.0},
        },
        {
            "id": "judge-b",
            "provider": "fake",
            "model_name": "judge-b",
            "owner": "BetaCorp",
            "pricing": {"input_per_mtok": 1.0, "output_per_mtok": 2.0},
        },
        {
            "id": "judge-c",
            "provider": "fake",
            "model_name": "judge-c",
            "owner": "GammaCorp",
            "pricing": {"input_per_mtok": 1.0, "output_per_mtok": 2.0},
        },
    ],
}


def git(root: Path, *args: str) -> str:
    return subprocess.run(["git", *args], cwd=root, check=True, capture_output=True, text=True).stdout


@pytest.fixture(autouse=True)
def _reset_fake():
    FakeProvider.script = {}
    FakeProvider.calls = []
    FakeProvider._retry_seen = set()
    yield


@pytest.fixture(autouse=True)
def _no_real_keys(monkeypatch):
    for k in (
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
        "XAI_API_KEY",
        "GEMINI_API_KEY",
        "GOOGLE_API_KEY",
        "MISTRAL_API_KEY",
        "DEEPSEEK_API_KEY",
        "OPENROUTER_API_KEY",
    ):
        monkeypatch.delenv(k, raising=False)


@pytest.fixture
def repo(tmp_path, monkeypatch) -> Path:
    """A throwaway git repository with the real questions and scoring code, and a fake-model registry."""
    root = tmp_path / "repo"
    root.mkdir()
    shutil.copytree(REAL_ROOT / "questions", root / "questions")
    shutil.copytree(REAL_ROOT / "ledger", root / "ledger", ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copytree(REAL_ROOT / "site", root / "site")
    (root / "config").mkdir()
    shutil.copy(REAL_ROOT / "config" / "run.yaml", root / "config" / "run.yaml")
    run_cfg = yaml.safe_load((root / "config" / "run.yaml").read_text())
    run_cfg["samples"] = 2
    run_cfg["backoff"] = {"base_s": 0.0, "max_s": 0.0}
    run_cfg["rate_limits"] = {"default": {"rpm": 0, "concurrency": 8}}
    run_cfg["analysis"]["embedding"] = {"backend": "lexical", "model": None, "chunk_words": 250}
    (root / "config" / "run.yaml").write_text(yaml.safe_dump(run_cfg, sort_keys=False))
    (root / "config" / "models.yaml").write_text(yaml.safe_dump(FAKE_MODELS, sort_keys=False))
    (root / "preregistration").mkdir()
    shutil.copy(REAL_ROOT / "preregistration" / "CHANGELOG.md", root / "preregistration" / "CHANGELOG.md")
    (root / "pyproject.toml").write_text("[project]\nname='x'\n")
    git(root, "init", "-q", "-b", "main")
    git(root, "config", "user.name", "Test")
    git(root, "config", "user.email", "test@example.invalid")
    git(root, "config", "commit.gpgsign", "false")
    git(
        root, "config", "gpg.program", shutil.which("false") or "/usr/bin/false"
    )  # signing fails fast, never prompts
    git(root, "add", "-A")
    git(root, "commit", "-q", "-m", "init")
    monkeypatch.setenv("LEDGER_ROOT", str(root))
    return root
