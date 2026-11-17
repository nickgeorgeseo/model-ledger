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
