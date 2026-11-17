"""Append-only, hash-chained JSONL storage.

Line format (byte-exact, language-independent):

    body = canonical_json({...record fields..., "prev_record_sha256": <hex>})
    record_sha256 = sha256(body as UTF-8)
    line = body[:-1] + ',"record_sha256":"' + record_sha256 + '"}'

To verify a line, strip the trailing `,"record_sha256":"<64 hex>"}`, put back the closing `}`, and hash
the result. No re-serialization is needed, so any language can verify with a regex and SHA-256.
The first record's prev_record_sha256 is 64 zeros. manifest.json pins the final hash and record count,
which also detects truncation (deleting records from the end).
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .util import canonical_json, sha256_hex, utc_now_iso

GENESIS = "0" * 64
_SUFFIX_RE = re.compile(r',"record_sha256":"([0-9a-f]{64})"\}$')


def seal(body: dict[str, Any], prev_hash: str) -> tuple[str, str, dict[str, Any]]:
    """Return (line, record_sha256, full_record) for a record body chained to prev_hash."""
    if "record_sha256" in body:
        raise ValueError("record body must not contain record_sha256")
    full = dict(body)
    full["prev_record_sha256"] = prev_hash
    c = canonical_json(full)
    h = sha256_hex(c)
    line = c[:-1] + ',"record_sha256":"' + h + '"}'
    full["record_sha256"] = h
    return line, h, full


def unseal(line: str) -> tuple[str, str]:
    """Split a stored line into (body_json, claimed_hash). Raises ValueError if malformed."""
    m = _SUFFIX_RE.search(line)
    if not m:
        raise ValueError("line does not end with a record_sha256 field")
    return line[: m.start()] + "}", m.group(1)


@dataclass
class VerifyReport:
    path: str
    ok: bool = True
    records: int = 0
    final_hash: str = GENESIS
    errors: list[str] = field(default_factory=list)

    def fail(self, msg: str) -> None:
        self.ok = False
        if len(self.errors) < 200:
            self.errors.append(msg)


def verify_lines(lines: list[str], path: str = "<memory>") -> VerifyReport:
    rep = VerifyReport(path=path)
    prev = GENESIS
    for i, raw in enumerate(lines, start=1):
        line = raw.rstrip("\n")
        if line.endswith("\r"):
            rep.fail(f"line {i}: CRLF line ending (records must end with \\n only)")
            line = line.rstrip("\r")
        try:
            body, claimed = unseal(line)
        except ValueError as e:
            rep.fail(f"line {i}: {e}")
            prev = None  # type: ignore[assignment]
            continue
        actual = sha256_hex(body)
        if actual != claimed:
            rep.fail(
                f"line {i}: record_sha256 mismatch (content was altered): stored {claimed[:12]}…, computed {actual[:12]}…"
            )
        try:
            obj = json.loads(body)
        except json.JSONDecodeError as e:
            rep.fail(f"line {i}: invalid JSON: {e}")
            prev = claimed
            continue
        if canonical_json(obj) != body:
            rep.fail(f"line {i}: body is not in canonical form")
        if "record_sha256" in obj:
            rep.fail(f"line {i}: record_sha256 appears inside the hashed body")
        if prev is not None and obj.get("prev_record_sha256") != prev:
            rep.fail(
                f"line {i}: chain broken: prev_record_sha256 is {str(obj.get('prev_record_sha256'))[:12]}…, "
                f"expected {prev[:12]}… (a record was inserted, removed, or reordered)"
            )
        prev = claimed
        rep.records += 1
    rep.final_hash = prev if prev else rep.final_hash
    return rep


def verify_file(path: Path) -> VerifyReport:
    if not path.exists():
        rep = VerifyReport(path=str(path))
        rep.fail("file does not exist")
        return rep
    raw = path.read_bytes()
    text = raw.decode("utf-8")
    lines = text.split("\n")
    rep_extra: list[str] = []
    if lines and lines[-1] == "":
        lines = lines[:-1]
    elif lines:
        rep_extra.append("file does not end with a newline (possible partial write)")
    rep = verify_lines(lines, str(path))
    for e in rep_extra:
        rep.fail(e)
    return rep


def parse_line(line: str) -> dict[str, Any]:
    body, h = unseal(line.rstrip("\n"))
    obj = json.loads(body)
    obj["record_sha256"] = h
    return obj


def read_records(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                out.append(parse_line(line))
    return out


class ChainWriter:
    """Append records to a hash-chained JSONL file. Re-opening an existing file resumes the chain.

    If the previous session crashed mid-write and left a partial final line, that fragment is moved to a
    side file (never silently dropped) and the chain continues from the last complete record.
    """

    def __init__(self, path: Path):
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.records: list[dict[str, Any]] = []
        self.last_hash = GENESIS
        self.recovered_fragments: list[str] = []
        if path.exists() and path.stat().st_size > 0:
            self._load_existing()
        self._fh = open(path, "a", encoding="utf-8", newline="\n")

    def _load_existing(self) -> None:
        raw = self.path.read_bytes()
        if not raw.endswith(b"\n"):
            cut = raw.rfind(b"\n") + 1
            fragment = raw[cut:]
            side = self.path.with_name(f"{self.path.name}.fragment-{utc_now_iso().replace(':', '')}")
            side.write_bytes(fragment)
            self.recovered_fragments.append(side.name)
            with open(self.path, "r+b") as f:
                f.truncate(cut)
        rep = verify_file(self.path)
        if not rep.ok:
            raise RuntimeError(
                f"refusing to append to a broken chain at {self.path}:\n  " + "\n  ".join(rep.errors[:10])
            )
        self.records = read_records(self.path)
        self.last_hash = rep.final_hash

    def append(self, body: dict[str, Any]) -> dict[str, Any]:
        line, h, full = seal(body, self.last_hash)
        self._fh.write(line + "\n")
        self._fh.flush()
        os.fsync(self._fh.fileno())
        self.last_hash = h
        self.records.append(full)
        return full

    def close(self) -> None:
        if not self._fh.closed:
            self._fh.close()

    def __enter__(self) -> ChainWriter:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
