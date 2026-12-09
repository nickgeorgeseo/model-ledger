"""`ledger verify <run dir>`: recompute a run's hash chain and check it against manifest.json."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .store import read_records, verify_file
from .util import file_sha256, repo_root


def verify_run(run_dir: Path) -> dict[str, Any]:
    out: dict[str, Any] = {"ok": True, "records": 0, "final_hash": None, "errors": [], "warnings": []}

    def fail(msg: str) -> None:
        out["ok"] = False
        out["errors"].append(msg)

    results = run_dir / "results.jsonl"
    rep = verify_file(results)
    out["records"] = rep.records
    out["final_hash"] = rep.final_hash
    for e in rep.errors:
        fail(e)
    mpath = run_dir / "manifest.json"
    if not mpath.exists():
        fail("manifest.json is missing")
        return out
    m = json.loads(mpath.read_text(encoding="utf-8"))
    if m.get("final_record_sha256") != rep.final_hash:
        fail(
            f"final hash {str(rep.final_hash)[:16]}… does not match manifest {str(m.get('final_record_sha256'))[:16]}… (records added, removed, or altered)"
        )
    if m.get("record_count") != rep.records:
        fail(f"record count {rep.records} does not match manifest {m.get('record_count')}")
    if results.exists() and m.get("results_file_sha256") != file_sha256(results):
        fail("results.jsonl SHA-256 does not match manifest")
    if m.get("purpose") == "practice" or str(m.get("run_id", "")).startswith("practice-"):
        _verify_practice(run_dir, m, rep.ok, out, fail)
        return out
    if m.get("purpose") == "watch" or str(m.get("run_id", "")).startswith("watch-"):
        _verify_watch(run_dir, m, rep.ok, out, fail)
        return out
    pref = m.get("preregistration")
    if not pref:
        out["warnings"].append("run has no pre-registration reference")
    else:
        pm = repo_root() / "preregistration" / pref["version"] / "manifest.json"
        if not pm.exists():
            fail(f"pre-registration {pref['version']} referenced by the run is missing")
        else:
            reg = json.loads(pm.read_text(encoding="utf-8"))
            if reg.get("combined_sha256") != pref.get("combined_sha256"):
                fail(
                    f"run's pre-registration hash does not match preregistration/{pref['version']}/manifest.json"
                )
        if rep.ok:
            off = sum(1 for r in read_records(results) if r.get("preregistration") != pref)
            if off:
                fail(f"{off} record(s) carry a different pre-registration reference than the manifest")
    return out


def _verify_practice(run_dir: Path, m: dict[str, Any], chain_ok: bool, out: dict[str, Any], fail) -> None:
    """A practice run (`ledger practice`) is labelled as one everywhere and never stored with real runs."""
    from .practice import PRACTICE_LABEL
    from .runner import PRACTICE_RUN_ID_RE

    _verify_unregistered(run_dir, m, chain_ok, out, fail, "practice", PRACTICE_LABEL, PRACTICE_RUN_ID_RE)


def _verify_watch(run_dir: Path, m: dict[str, Any], chain_ok: bool, out: dict[str, Any], fail) -> None:
    """A watch run (`ledger watch`) is labelled as one everywhere and never stored with real runs."""
    from .runner import WATCH_RUN_ID_RE
    from .watch import WATCH_LABEL

    _verify_unregistered(run_dir, m, chain_ok, out, fail, "watch", WATCH_LABEL, WATCH_RUN_ID_RE)


def _verify_unregistered(
    run_dir: Path,
    m: dict[str, Any],
    chain_ok: bool,
    out: dict[str, Any],
    fail,
    purpose: str,
    label: str,
    id_re,
) -> None:
    real = (repo_root() / "data" / "runs").resolve()
    if real in run_dir.resolve().parents:
        fail(f"{purpose} run stored under {real}: {purpose} runs never belong with real runs")
    if m.get("purpose") != purpose or m.get("label") != label:
        fail(f"manifest must have purpose '{purpose}' and label '{label}'")
    if not id_re.match(str(m.get("run_id", ""))):
        fail(f"{purpose} run id {m.get('run_id')!r} must start with '{purpose}-'")
    if m.get("preregistration") is not None:
        fail(f"a {purpose} run must not carry a pre-registration reference")
    if chain_ok:
        recs = read_records(run_dir / "results.jsonl")
        if any(r.get("preregistration") is not None for r in recs):
            fail(f"record(s) in a {purpose} run carry a pre-registration reference")
        if any(r.get("run_id") != m.get("run_id") for r in recs):
            fail("record(s) carry a different run id than the manifest")
    out["warnings"].append(f"{label} (no pre-registration)")
