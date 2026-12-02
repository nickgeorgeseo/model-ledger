"""Shared fixtures. Nothing here touches the network or the real repository's data."""

from __future__ import annotations

import hashlib
import shutil
import subprocess
from functools import lru_cache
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


PILOT_QUESTIONS = ["competitors-002", "control-001", "government-001", "owner-001", "self-001"]
GATE = dict(
    selected_model_ids=["alpha-1", "beta-1"],
    samples=2,
    temperature=0.7,
    max_tokens=16000,
    system_prompt=None,
    question_ids=PILOT_QUESTIONS,
)

# --- a test drand chain ----------------------------------------------------------------------------
# Same scheme as drand quicknet (BLS on G1, unchained), but with a secret key the tests know, so they can
# publish valid rounds offline. One round per hour from 2023; TEST_ROUND is in 2137, always far enough ahead.
TEST_SK = 0x6D6F64656C2D6C6564676572
TEST_GENESIS = 1_700_000_000
TEST_PERIOD = 3600
TEST_ROUND = 1_000_000
TEST_ROUND_TIME = TEST_GENESIS + (TEST_ROUND - 1) * TEST_PERIOD
AFTER_ROUND = TEST_ROUND_TIME + 60


@lru_cache(maxsize=1)
def test_public_key() -> str:
    from py_ecc.bls.point_compression import compress_G2
    from py_ecc.optimized_bls12_381 import G2, multiply

    x, y = compress_G2(multiply(G2, TEST_SK))
    return x.to_bytes(48, "big").hex() + y.to_bytes(48, "big").hex()


TEST_BEACON = {
    "type": "drand",
    "network": "testnet",
    "chain_hash": "ab" * 32,
    "public_key": None,  # filled by beacon_config()
    "scheme": "bls-unchained-g1-rfc9380",
    "genesis_time": TEST_GENESIS,
    "period_s": TEST_PERIOD,
    "relays": ["https://relay-a.invalid", "https://relay-b.invalid"],
}


def beacon_config() -> dict:
    return {**TEST_BEACON, "public_key": test_public_key()}


@lru_cache(maxsize=64)
def sign_round(r: int, sk: int = TEST_SK) -> tuple[tuple[str, object], ...]:
    from py_ecc.bls.hash_to_curve import hash_to_G1
    from py_ecc.bls.point_compression import compress_G1
    from py_ecc.optimized_bls12_381 import multiply

    from ledger.draw import SCHEMES, beacon_message

    h = hash_to_G1(beacon_message(r), SCHEMES["bls-unchained-g1-rfc9380"], hashlib.sha256)
    sig = compress_G1(multiply(h, sk)).to_bytes(48, "big")
    return (("round", r), ("randomness", hashlib.sha256(sig).hexdigest()), ("signature", sig.hex()))


def signed(r: int, sk: int = TEST_SK) -> dict:
    return dict(sign_round(r, sk))


class FakeDrand:
    """Stands in for the drand relays: serves the rounds given, and reports `latest` as the newest round."""

    def __init__(self, rounds: dict[int, dict] | None = None, latest: int | None = None):
        self.rounds = dict(rounds or {})
        self.latest = latest if latest is not None else max(self.rounds, default=None)
        self.asked: list[int] = []

    @classmethod
    def publishing(cls, *rounds: int, latest: int | None = None) -> FakeDrand:
        return cls({r: signed(r) for r in rounds}, latest)

    def check_chain(self) -> list[str]:
        return []

    def get_round(self, r: int) -> dict | None:
        self.asked.append(r)
        b = self.rounds.get(r)
        return {**b, "served_by": ["https://relay-a.invalid"]} if b else None

    def latest_round(self) -> int | None:
        return self.latest


def record_test_draw(
    repo: Path, version: str = "pilot-v0", client: FakeDrand | None = None, commit: bool = True
):
    from ledger.draws import record_draw

    rec = record_draw(
        version,
        root=repo,
        client=client or FakeDrand.publishing(TEST_ROUND),
        now=AFTER_ROUND,
        log=lambda s: None,
    )
    if commit:
        git(repo, "add", "preregistration/draws")
        git(repo, "commit", "-q", "-m", f"draw {version}")
    return rec


def git(root: Path, *args: str) -> str:
    return subprocess.run(["git", *args], cwd=root, check=True, capture_output=True, text=True).stdout


def register(repo: Path, version: str = "pilot-v0", external: bool = True, draw: bool = True, **kw):
    """Register (unsigned tag) and, unless external=False, record and commit the externally posted hash, then
    (unless draw=False) the question draw from the test beacon's committed round."""
    from ledger.prereg import preregister, record_external_hash

    m = preregister(version, allow_unsigned=True, root=repo, log=lambda s: None, **kw)
    if external:
        record_external_hash(
            version,
            sha256=m["files"]["canonical.json"],
            where="https://example.invalid/post/1",
            root=repo,
            log=lambda s: None,
        )
        git(repo, "add", "preregistration/external")
        git(repo, "commit", "-q", "-m", f"external hash {version}")
        if draw:
            record_test_draw(repo, version)
    return m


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
    run_cfg["draw"]["beacon"] = beacon_config()
    run_cfg["draw"]["versions"] = {
        "pilot-v0": {"round": TEST_ROUND, "select": "all"},
        "v1": {"round": TEST_ROUND, "select": "all"},
    }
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
