"""Frozen baselines: accept (a signed, deliberate action), load, verify, and compare runs against them.

Layout, one directory per accepted baseline, written once and never changed:

    baselines/<model id>/b1/baseline.json   design (N, alpha, power), source run, sign-off, lineage, hashes
    baselines/<model id>/b1/floors.jsonl    one line per prompt: full outcome distribution, rate, spread,
                                            and the record_sha256 of every raw output it was computed from
    baselines/<model id>/b2/...             a re-baseline; b1 stays published next to it

The raw outputs themselves stay in the source run's hash-chained data/runs/<run>/results.jsonl, which is
append-only and checked by CI. `baseline.json` carries `baseline_sha256` = sha256(canonical_json(the file's
object without that field)), and each re-baseline names the baseline it supersedes by id and hash, so
every model's baselines form a hash chain. Nothing in this module updates or deletes a baseline; the only
write is creating a new directory.
"""

from __future__ import annotations

import json
import os
import re
import shutil
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

from . import __version__
from .analyze import baseline as B
from .questions import Question, load_question_set
from .util import canonical_json, git_info, repo_root, sha256_hex, utc_now_iso

BASELINE_FILE = "baseline.json"
FLOORS_FILE = "floors.jsonl"
COMPARISON_FILE = "baseline_comparison.json"
ID_RE = re.compile(r"^b([1-9][0-9]*)$")
REASON_MIN_CHARS = 20
IMMUTABILITY = (
    "This baseline is frozen: it is never edited or deleted, and later runs never update it. A new baseline "
    "is a new directory with its own sign-off that names this one in `supersedes`."
)


class BaselineError(RuntimeError):
    pass


def baselines_root(root: Path | None = None) -> Path:
    return (root or repo_root()) / "baselines"


# --- sign-off --------------------------------------------------------------------------------------
def _parse_cause(value: Any) -> bool | None:
    if value is None or isinstance(value, bool):
        return value
    v = str(value).strip().lower()
    if v in ("yes", "y", "true"):
        return True
    if v in ("no", "n", "false"):
        return False
    raise BaselineError(f"cause_understood must be yes or no, got {value!r}")


def validate_signoff(
    owner: str | None,
    date_str: str | None,
    reason: str | None,
    cause_understood: Any = None,
    *,
    drift_flagged_runs: list[str] | None = None,
    today: date | None = None,
) -> dict[str, Any]:
    """Return the sign-off record, or raise BaselineError naming everything missing. Nothing is written."""
    today = today or datetime.now(UTC).date()
    flagged = list(drift_flagged_runs or [])
    problems = []
    if not owner or not owner.strip():
        problems.append("--owner: who is accepting this baseline")
    parsed = None
    if not date_str or not str(date_str).strip():
        problems.append("--date: the date of this decision, YYYY-MM-DD")
    else:
        try:
            parsed = date.fromisoformat(str(date_str).strip())
        except ValueError:
            problems.append(f"--date: {date_str!r} is not a YYYY-MM-DD date")
        else:
            if parsed > today + timedelta(days=1):
                problems.append(f"--date: {parsed} is in the future")
    if not reason or len(reason.strip()) < REASON_MIN_CHARS:
        problems.append(f"--reason: a written reason of at least {REASON_MIN_CHARS} characters")
    cause = _parse_cause(cause_understood)
    if flagged and cause is None:
        problems.append(
            "--cause-understood yes|no: drift was flagged against the current baseline in run(s) "
            f"{', '.join(flagged)}, so the sign-off must say whether its cause is understood"
        )
    if problems:
        raise BaselineError("baseline not accepted. Missing or invalid:\n  " + "\n  ".join(problems))
    return {
        "owner": owner.strip(),  # type: ignore[union-attr]
        "date": parsed.isoformat(),  # type: ignore[union-attr]
        "reason": reason.strip(),  # type: ignore[union-attr]
        "cause_understood": cause,
        "drift_flagged_runs": flagged,
        "recorded_utc": utc_now_iso(),
    }


# --- loading ---------------------------------------------------------------------------------------
def _id_num(name: str) -> int | None:
    m = ID_RE.match(name)
    return int(m.group(1)) if m else None


def baseline_dirs(model_id: str, root: Path | None = None) -> list[Path]:
    """Accepted baselines for a model, oldest first."""
    d = baselines_root(root) / model_id
    if not d.is_dir():
        return []
    found = [p for p in d.iterdir() if p.is_dir() and _id_num(p.name) and (p / BASELINE_FILE).exists()]
    return sorted(found, key=lambda p: _id_num(p.name) or 0)


def all_baseline_dirs(root: Path | None = None) -> list[Path]:
    r = baselines_root(root)
    if not r.is_dir():
        return []
    return [b for m in sorted(p.name for p in r.iterdir() if p.is_dir()) for b in baseline_dirs(m, root)]


def current_baseline_dir(model_id: str, root: Path | None = None) -> Path | None:
    dirs = baseline_dirs(model_id, root)
    return dirs[-1] if dirs else None


def doc_sha256(doc: dict[str, Any]) -> str:
    return sha256_hex(canonical_json({k: v for k, v in doc.items() if k != "baseline_sha256"}))


def floors_bytes(floors: list[dict[str, Any]]) -> bytes:
    return ("".join(canonical_json(f) + "\n" for f in floors)).encode("utf-8")


def load_baseline(bdir: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Load a baseline and check its own hashes. Raises BaselineError if it was altered."""
    doc = json.loads((bdir / BASELINE_FILE).read_text(encoding="utf-8"))
    if doc.get("baseline_sha256") != doc_sha256(doc):
        raise BaselineError(f"{bdir}: baseline.json was altered (baseline_sha256 does not match its content)")
    raw = (bdir / FLOORS_FILE).read_bytes()
    if sha256_hex(raw) != (doc.get("files") or {}).get(FLOORS_FILE):
        raise BaselineError(f"{bdir}: floors.jsonl was altered (its SHA-256 does not match baseline.json)")
    floors = [json.loads(line) for line in raw.decode("utf-8").splitlines() if line.strip()]
    return doc, floors


def scoring_fingerprint(version: str, root: Path | None = None) -> dict[str, str | None]:
    """Hashes of the registered scoring files. Two registrations with equal fingerprints score identically."""
    p = (root or repo_root()) / "preregistration" / version / "manifest.json"
    files = json.loads(p.read_text(encoding="utf-8")).get("files", {}) if p.exists() else {}
    return {name: files.get(name) for name in ("scoring.yaml", "scoring_code.json")}


def _expected(questions: list[Question]) -> dict[str, list[dict[str, Any]]]:
    return {q.id: q.expected_facts for q in questions if q.expected_facts}


def flagged_drift_runs(doc: dict[str, Any], root: Path | None = None) -> list[str]:
    """Runs whose published comparison flagged drift against this exact baseline."""
    adir = (root or repo_root()) / "analysis"
    out = []
    for p in sorted(adir.glob(f"*/{COMPARISON_FILE}")) if adir.is_dir() else []:
        try:
            m = json.loads(p.read_text(encoding="utf-8")).get("models", {}).get(doc["model_id"]) or {}
        except json.JSONDecodeError:
            continue
        if (
            m.get("baseline_id") == doc["baseline_id"]
            and m.get("baseline_sha256") == doc["baseline_sha256"]
            and (m.get("flagged") or 0) > 0
        ):
            out.append(p.parent.name)
    return out


# --- accept ----------------------------------------------------------------------------------------
def accept_baseline(
    run_id: str,
    model_id: str,
    *,
    owner: str | None,
    date: str | None,
    reason: str | None,
    cause_understood: Any = None,
    root: Path | None = None,
    log=print,
) -> dict[str, Any]:
    """Freeze a model's outcomes in a run as its new baseline. Raises BaselineError and writes nothing if
    the sign-off is incomplete, the run is unusable, or any prompt has fewer than N valid outcomes."""
    from . import prereg
    from .analyze.pipeline import latest_records, load_run

    root = root or repo_root()
    previous = current_baseline_dir(model_id, root)
    prev_doc = None
    flagged: list[str] = []
    if previous is not None:
        prev_doc, _ = load_baseline(previous)
        flagged = flagged_drift_runs(prev_doc, root)
    signoff = validate_signoff(owner, date, reason, cause_understood, drift_flagged_runs=flagged)

    run_dir = root / "data" / "runs" / run_id
    if not (run_dir / "manifest.json").exists():
        raise BaselineError(f"no run at {run_dir}")
    try:
        manifest, records = load_run(run_dir)
    except RuntimeError as e:
        raise BaselineError(str(e)) from e
    pref = manifest.get("preregistration") or {}
    version = pref.get("version")
    if not version:
        raise BaselineError("the run has no pre-registration reference; a baseline needs one (Rule 3)")
    try:
        ref = prereg.scoring_gate(version, root)
    except prereg.PreregError as e:
        raise BaselineError(str(e)) from e
    if ref["combined_sha256"] != pref.get("combined_sha256"):
        raise BaselineError(f"run {run_id} was collected under a different registration of {version}")
    cfg = (prereg.load_prereg_yaml(version, "scoring.yaml", root) or {}).get("baseline")
    if not cfg:
        raise BaselineError(
            f"pre-registration {version} has no baseline design; register a version that does"
        )
    mine = [r for r in latest_records(records) if r["model_id"] == model_id]
    if not mine:
        raise BaselineError(f"run {run_id} has no records for model {model_id}")
    groups = B.group_prompts(mine)
    design = B.design(cfg, len(groups))
    floors = B.prompt_floors(mine, _expected(load_question_set(version, root)), design)
    short = [f for f in floors if f["n"] < design["n_required"]]
    if short:
        listed = ", ".join(f"{f['item_id']}/{f['variant']} ({f['n']})" for f in short[:8])
        raise BaselineError(
            f"{len(short)} of {len(floors)} prompts have fewer than N = {design['n_required']} valid outcomes "
            f"(errors do not count): {listed}{' …' if len(short) > 8 else ''}. Collect with "
            f"`ledger run --baseline --run-id {run_id}` and `--retry-errors` until every prompt has N."
        )
    versions = sorted({v for f in floors for v in f["returned_model_versions"]})
    if len(versions) > 1:
        raise BaselineError(
            f"the API returned more than one model version during this run ({versions}); a baseline must "
            "come from a single model. Collect a new baseline run."
        )
    snap = (manifest.get("models") or {}).get(model_id) or {}
    base = baselines_root(root) / model_id
    existing = [n for n in (_id_num(p.name) for p in base.iterdir()) if n] if base.is_dir() else []
    new_id = f"b{max(existing, default=0) + 1}"
    doc: dict[str, Any] = {
        "baseline_format": 1,
        "model_id": model_id,
        "baseline_id": new_id,
        "created_utc": utc_now_iso(),
        "model": {
            "requested_model": mine[0]["requested_model"],
            "provider": mine[0]["provider"],
            "owner": mine[0]["owner"],
            "display_name": snap.get("display_name"),
            "params": snap.get("params"),
            "returned_model_versions": versions,
        },
        "question_set_version": manifest.get("question_set_version"),
        "preregistration": pref,
        "scoring_fingerprint": scoring_fingerprint(version, root),
        "source_run": {
            "run_id": run_id,
            "results_file": f"data/runs/{run_id}/results.jsonl",
            "final_record_sha256_at_acceptance": manifest.get("final_record_sha256"),
            "records_used": sum(f["calls"] for f in floors),
        },
        "design": design,
        "definitions": B.DEFINITIONS,
        "summary": {
            "prompts": len(floors),
            "min_n": min(f["n"] for f in floors),
            "max_n": max(f["n"] for f in floors),
            "prompts_with_events": sum(1 for f in floors if f["events"]),
        },
        "files": {FLOORS_FILE: sha256_hex(floors_bytes(floors))},
        "signoff": signoff,
        "supersedes": {"baseline_id": prev_doc["baseline_id"], "baseline_sha256": prev_doc["baseline_sha256"]}
        if prev_doc
        else None,
        "immutability": IMMUTABILITY,
        "code": {**git_info(root), "ledger_version": __version__},
    }
    doc["baseline_sha256"] = doc_sha256(doc)
    _write_new(base, new_id, doc, floors)
    log(
        f"accepted baseline {model_id}/{new_id}: {len(floors)} prompts, N = {design['n_required']}, "
        f"sha256 {doc['baseline_sha256']}"
        + (f"; supersedes {prev_doc['baseline_id']} (kept)" if prev_doc else "")
    )
    return doc


def _write_new(base: Path, new_id: str, doc: dict[str, Any], floors: list[dict[str, Any]]) -> None:
    final = base / new_id
    if final.exists():
        raise BaselineError(f"{final} already exists; baselines are never overwritten")
    base.mkdir(parents=True, exist_ok=True)
    tmp = base / f".tmp-{new_id}-{os.getpid()}"
    tmp.mkdir()
    try:
        with open(tmp / FLOORS_FILE, "xb") as f:
            f.write(floors_bytes(floors))
        with open(tmp / BASELINE_FILE, "x", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(doc, indent=2, ensure_ascii=False) + "\n")
        if final.exists():
            raise BaselineError(f"{final} already exists; baselines are never overwritten")
        os.rename(tmp, final)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise


# --- verify ----------------------------------------------------------------------------------------
def _same(a: Any, b: Any) -> bool:
    if isinstance(a, float) or isinstance(b, float):
        if a is None or b is None:
            return a is b
        return abs(float(a) - float(b)) <= 1e-9 * max(1.0, abs(float(a)), abs(float(b)))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b, strict=True))
    return a == b


def _scoring_code_matches(version: str, root: Path) -> bool:
    p = root / "preregistration" / version / "scoring_code.json"
    if not p.exists():
        return False
    registered = json.loads(p.read_text(encoding="utf-8")).get("files", {})
    current = {
        str(f.relative_to(root)): sha256_hex(f.read_bytes())
        for f in sorted((root / "ledger" / "analyze").rglob("*.py"))
    }
    return registered == current


def verify_baseline(bdir: Path, root: Path | None = None) -> dict[str, Any]:
    """Check a baseline's hashes, sign-off, lineage, and source records, and recompute its floors."""
    from .analyze.pipeline import load_run
    from .store import read_records

    root = root or repo_root()
    out: dict[str, Any] = {"path": str(bdir), "ok": True, "errors": [], "warnings": []}

    def fail(msg: str) -> None:
        out["ok"] = False
        out["errors"].append(msg)

    on_disk = {p.name for p in bdir.iterdir()}
    for extra in sorted(on_disk - {BASELINE_FILE, FLOORS_FILE}):
        fail(f"unexpected file in a frozen baseline: {extra}")
    try:
        doc, floors = load_baseline(bdir)
    except (BaselineError, FileNotFoundError, json.JSONDecodeError) as e:
        fail(str(e))
        return out
    out.update(
        {
            "model_id": doc.get("model_id"),
            "baseline_id": doc.get("baseline_id"),
            "sha256": doc["baseline_sha256"],
        }
    )
    if doc.get("model_id") != bdir.parent.name or doc.get("baseline_id") != bdir.name:
        fail("model_id or baseline_id does not match the directory")
    s = doc.get("signoff") or {}
    try:
        validate_signoff(
            s.get("owner"),
            s.get("date"),
            s.get("reason"),
            s.get("cause_understood"),
            drift_flagged_runs=s.get("drift_flagged_runs"),
            today=date.max - timedelta(days=2),
        )
    except BaselineError as e:
        fail(f"sign-off is incomplete: {e}")
    num = _id_num(bdir.name) or 0
    sup = doc.get("supersedes")
    if num == 1 and sup is not None:
        fail("b1 must not supersede anything")
    if num > 1:
        prev = bdir.parent / f"b{num - 1}"
        if not sup or sup.get("baseline_id") != prev.name:
            fail(f"{bdir.name} must name {prev.name} in supersedes")
        elif not (prev / BASELINE_FILE).exists():
            fail(f"superseded baseline {prev.name} is missing (old baselines stay published)")
        else:
            try:
                prev_doc, _ = load_baseline(prev)
                if prev_doc["baseline_sha256"] != sup.get("baseline_sha256"):
                    fail(f"supersedes hash does not match {prev.name}'s baseline_sha256")
            except BaselineError as e:
                fail(f"superseded baseline is invalid: {e}")

    src = doc["source_run"]
    run_dir = root / "data" / "runs" / src["run_id"]
    try:
        load_run(run_dir)
    except (RuntimeError, FileNotFoundError) as e:
        fail(f"source run {src['run_id']}: {e}")
        return out
    by_hash = {r["record_sha256"]: r for r in read_records(run_dir / "results.jsonl")}
    if src.get("final_record_sha256_at_acceptance") not in by_hash:
        fail("the source run no longer contains the record that was its last at acceptance")
    used: list[dict[str, Any]] = []
    for f in floors:
        for h in f["record_sha256"]:
            r = by_hash.get(h)
            if r is None or r["model_id"] != doc["model_id"]:
                fail(f"{f['item_id']}/{f['variant']}: raw record {h[:12]}… is missing from the source run")
            else:
                used.append(r)
    version = (doc.get("preregistration") or {}).get("version")
    if out["ok"] and version and _scoring_code_matches(version, root):
        cfg = {k: doc["design"][k] for k in ("min_detectable_shift", "alpha", "power", "correction")}
        design = B.design(cfg, len(floors))
        if not _same(design, doc["design"]):
            fail("design (N, alpha per prompt, power) does not recompute to the stored values")
        recomputed = B.prompt_floors(used, _expected(load_question_set(version, root)), design)
        bad = [
            f"{a['item_id']}/{a['variant']}"
            for a, b in zip(recomputed, floors, strict=False)
            if not _same(a, b)
        ]
        if len(recomputed) != len(floors) or bad:
            fail(f"floors do not recompute from the raw outputs: {bad[:5] or 'prompt count differs'}")
    elif out["ok"]:
        out["warnings"].append(
            "scoring code differs from this baseline's registration; floors not recomputed"
        )
    return out


# --- compare ---------------------------------------------------------------------------------------
def compare_run_to_baselines(
    run_id: str,
    records: list[dict[str, Any]],
    run_manifest: dict[str, Any],
    questions: list[Question],
    root: Path | None = None,
) -> dict[str, Any] | None:
    """Compare each model in a run (latest records) with its current frozen baseline. Read-only for baselines.
    Returns None when no model in the run has a baseline."""
    root = root or repo_root()
    expected = _expected(questions)
    version = (run_manifest.get("preregistration") or {}).get("version")
    run_fp = scoring_fingerprint(version, root) if version else None
    models: dict[str, Any] = {}
    prompts: list[dict[str, Any]] = []
    for mid in sorted({r["model_id"] for r in records}):
        bdir = current_baseline_dir(mid, root)
        if bdir is None:
            models[mid] = {"status": "no_baseline"}
            continue
        doc, floors = load_baseline(bdir)  # raises if the baseline was altered: never compare against one
        if run_fp != doc["scoring_fingerprint"]:
            models[mid] = {
                "status": "not_comparable",
                "baseline_id": doc["baseline_id"],
                "baseline_sha256": doc["baseline_sha256"],
                "reason": "the run was scored under different registered scoring files than the baseline",
            }
            continue
        res = B.compare(doc, floors, [r for r in records if r["model_id"] == mid], expected)
        models[mid] = res["summary"]
        prompts.extend({"model_id": mid, **row} for row in res["prompts"])
    if all(m["status"] == "no_baseline" for m in models.values()):
        return None
    return {
        "run_id": run_id,
        "generated_utc": utc_now_iso(),
        "run_final_record_sha256": run_manifest.get("final_record_sha256"),
        "preregistration": run_manifest.get("preregistration"),
        "test": B.DEFINITIONS["test_detail"],
        "flag_rule": B.DEFINITIONS["flag_rule"],
        "models": models,
        "prompts": prompts,
    }
