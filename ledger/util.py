"""Small shared helpers: canonical JSON, hashing, paths, git metadata, secret redaction."""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

# Environment variables that may hold provider credentials. Their values are scrubbed from anything
# written to disk, even if a provider echoes them back in an error message.
SECRET_ENV_VARS = (
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
    "XAI_API_KEY",
    "GOOGLE_API_KEY",
    "GEMINI_API_KEY",
    "MISTRAL_API_KEY",
    "DEEPSEEK_API_KEY",
    "OPENROUTER_API_KEY",
)
SENSITIVE_KEYS = {"authorization", "api_key", "api-key", "x-api-key", "x-goog-api-key", "apikey"}


def repo_root() -> Path:
    """The repository root: LEDGER_ROOT if set, else the parent of the ledger package."""
    env = os.environ.get("LEDGER_ROOT")
    if env:
        return Path(env).resolve()
    return Path(__file__).resolve().parent.parent


def canonical_json(obj: Any) -> str:
    """Deterministic JSON: sorted keys, no whitespace, UTF-8 (not ASCII-escaped), no NaN/Infinity."""
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def sha256_hex(data: str | bytes) -> str:
    if isinstance(data, str):
        data = data.encode("utf-8")
    return hashlib.sha256(data).hexdigest()


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def utc_now_iso() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def current_month_id() -> str:
    return datetime.now(UTC).strftime("%Y-%m")


def git_info(root: Path | None = None) -> dict[str, Any]:
    root = root or repo_root()
    info: dict[str, Any] = {"commit": None, "dirty": None}
    try:
        info["commit"] = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, check=True
        ).stdout.strip()
        status = subprocess.run(
            ["git", "status", "--porcelain", "--", "ledger", "config", "questions"],
            cwd=root,
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        info["dirty"] = bool(status.strip())
    except (subprocess.CalledProcessError, FileNotFoundError):
        pass
    return info


def slug(text: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return s or "x"


def known_secrets() -> list[str]:
    vals = []
    for name in SECRET_ENV_VARS:
        v = os.environ.get(name)
        if v and len(v) >= 8:
            vals.append(v)
    return vals


def redact(obj: Any, secrets: list[str] | None = None) -> Any:
    """Return a copy with credential values and credential-named fields removed."""
    secrets = known_secrets() if secrets is None else secrets

    def _scrub_str(s: str) -> str:
        for sec in secrets:
            if sec in s:
                s = s.replace(sec, "[REDACTED]")
        return s

    def _walk(o: Any) -> Any:
        if isinstance(o, dict):
            out = {}
            for k, v in o.items():
                if isinstance(k, str) and k.lower() in SENSITIVE_KEYS:
                    out[k] = "[REDACTED]"
                else:
                    out[k] = _walk(v)
            return out
        if isinstance(o, list):
            return [_walk(v) for v in o]
        if isinstance(o, str):
            return _scrub_str(o)
        return o

    return _walk(obj)


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, sort_keys=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)
