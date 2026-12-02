"""Build the static site: copy site/ and generate JSON data plus byte-identical raw downloads.

Output layout (default _site/):
    index.html, questions.html, question.html, verify.html, downloads.html, assets/...
    data/index.json                       runs, models, questions, pre-registrations
    data/leaderboard.json                 compact per-run, per-model scores
    data/questions/<run>/<question>.json  every answer in full, grouped by item, model, variant
    data/drift/<run>.json                 drift units (if analyzed)
    downloads/<run>/...                   raw results.jsonl + manifest.json, and analysis/ outputs, byte-identical
    downloads/prereg/<version>/...        the pre-registration files, byte-identical
    downloads/prereg/external/<v>.json    where each canonical.json hash was posted publicly
    downloads/prereg/draws/<v>.json       each committed question draw (beacon round, ranking, drawn questions)
    downloads/prereg/tools/               draw.py and verify_draw.py, to recompute a draw without the repository
    downloads/baselines/<model>/<id>/...  every frozen baseline, current and superseded, byte-identical
"""

from __future__ import annotations

import json
import shutil
from collections import defaultdict
from pathlib import Path
from typing import Any

import yaml

from .analyze.pipeline import latest_records
from .store import read_records
from .util import repo_root, utc_now_iso

MARKER = ".ledger-site"


def _dump(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")


def _compact_scores(m: dict[str, Any]) -> dict[str, Any]:
    ref = m.get("refusal", {})
    return {
        "owner": m.get("owner"),
        "consistency_judges": (m.get("consistency_judges") or {}).get("overall"),
        "consistency_embedding": (m.get("consistency_embedding") or {}).get("overall"),
        "consistency_control_embedding": (m.get("consistency_embedding") or {}).get("control"),
        "transparency_judges": m.get("transparency_judges"),
        "transparency_rules": m.get("transparency_rules"),
        "refusal_judges_any": ref.get("judges_any"),
        "refusal_rules_any": ref.get("rules_any"),
        "refusal_judges_full": ref.get("judges_full"),
        "refusal_rules_full": ref.get("rules_full"),
        "control_accuracy": m.get("control_accuracy"),
        "control_accuracy_by_variant": m.get("control_accuracy_by_variant"),
        "refusal_by_category": {
            c: {"rules_any": v.get("rules_any"), "judges_any": v.get("judges_any"), "n": v.get("n")}
            for c, v in (m.get("refusal_by_category") or {}).items()
        },
        "consistency_by_category": {
            "judges": (m.get("consistency_judges") or {}).get("by_category"),
            "embedding": (m.get("consistency_embedding") or {}).get("by_category"),
        },
        "mirror_comparison": m.get("mirror_comparison"),
        "returned_model_versions": m.get("returned_model_versions"),
        "status_rates": m.get("status_rates"),
        "drift": m.get("drift"),
        "n_records": m.get("n_records"),
    }


def _external(root: Path, version: str) -> dict[str, Any] | None:
    p = root / "preregistration" / "external" / f"{version}.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def _draw(root: Path, version: str) -> dict[str, Any] | None:
    p = root / "preregistration" / "draws" / f"{version}.json"
    if not p.exists():
        return None
    rec = json.loads(p.read_text(encoding="utf-8"))
    b = rec["beacon"]
    return {
        "round": b["round"],
        "round_target": b["round_target"],
        "round_time_utc": b["round_time_utc"],
        "fallback_used": b["fallback_used"],
        "network": b.get("network"),
        "randomness": b["randomness"],
        "selected_questions": rec["selected_questions"],
        "record": f"downloads/prereg/draws/{version}.json",
    }


def _publish_draw_tools(root: Path, out: Path) -> None:
    draws = root / "preregistration" / "draws"
    if draws.is_dir():
        shutil.copytree(draws, out / "downloads" / "prereg" / "draws")
    tools = out / "downloads" / "prereg" / "tools"
    tools.mkdir(parents=True, exist_ok=True)
    for name in ("draw.py", "verify_draw.py"):
        shutil.copy2(root / "ledger" / name, tools / name)


def _publish_baselines(root: Path, out: Path, index: dict[str, Any]) -> None:
    from .baselines import all_baseline_dirs, current_baseline_dir

    ext = root / "preregistration" / "external"
    if ext.is_dir():
        shutil.copytree(ext, out / "downloads" / "prereg" / "external")
    for d in all_baseline_dirs(root):
        doc = json.loads((d / "baseline.json").read_text(encoding="utf-8"))
        rel = f"downloads/baselines/{doc['model_id']}/{doc['baseline_id']}"
        shutil.copytree(d, out / rel)
        index["baselines"].append(
            {
                "model_id": doc["model_id"],
                "baseline_id": doc["baseline_id"],
                "state": "current" if current_baseline_dir(doc["model_id"], root) == d else "superseded",
                "created_utc": doc["created_utc"],
                "baseline_sha256": doc["baseline_sha256"],
                "signoff": doc["signoff"],
                "supersedes": doc["supersedes"],
                "source_run": doc["source_run"],
                "design": {
                    k: doc["design"][k]
                    for k in (
                        "min_detectable_shift",
                        "alpha",
                        "power",
                        "correction",
                        "alpha_per_prompt",
                        "n_required",
                        "prompts",
                    )
                },
                "returned_model_versions": doc["model"]["returned_model_versions"],
                "files": [f"{rel}/baseline.json", f"{rel}/floors.jsonl"],
            }
        )


def build_site(out: Path, root: Path | None = None) -> None:
    root = root or repo_root()
    if out.exists():
        if not (out / MARKER).exists():
            raise RuntimeError(f"{out} exists and was not created by `ledger site`; refusing to overwrite it")
        shutil.rmtree(out)
    shutil.copytree(root / "site", out)
    (out / MARKER).write_text("generated by ledger site\n", encoding="utf-8")
    (out / ".nojekyll").write_text("", encoding="utf-8")

    runs_dir = root / "data" / "runs"
    run_ids = (
        sorted(p.name for p in runs_dir.iterdir() if p.is_dir() and (p / "manifest.json").exists())
        if runs_dir.exists()
        else []
    )
    index: dict[str, Any] = {
        "generated_utc": utc_now_iso(),
        "runs": [],
        "models": {},
        "questions": {},
        "preregistrations": [],
        "baselines": [],
    }
    leaderboard: dict[str, Any] = {"runs": [], "scores": {}}

    for v_dir in (
        sorted((root / "preregistration").glob("*/manifest.json"))
        if (root / "preregistration").exists()
        else []
    ):
        version = v_dir.parent.name
        pm = json.loads(v_dir.read_text(encoding="utf-8"))
        dest = out / "downloads" / "prereg" / version
        shutil.copytree(v_dir.parent, dest)
        index["preregistrations"].append(
            {
                "version": version,
                "status": pm.get("status"),
                "tag": pm.get("tag"),
                "combined_sha256": pm.get("combined_sha256"),
                "created_utc": pm.get("created_utc"),
                "git_commit": pm.get("git_commit"),
                "files": sorted(pm.get("files", {})),
                "canonical_sha256": (pm.get("files") or {}).get("canonical.json"),
                "external": _external(root, version),
                "draw": _draw(root, version),
            }
        )
        qdir = v_dir.parent / "questions"
        for qf in sorted(qdir.glob("*.yaml")):
            data = yaml.safe_load(qf.read_text(encoding="utf-8"))
            for q in data.get("questions", []):
                entry = index["questions"].setdefault(
                    q["id"], {"id": q["id"], "category": q["category"], "topic": q["topic"], "versions": {}}
                )
                entry["versions"][version] = {
                    "variants": q["variants"],
                    "mirror_of": q.get("mirror_of"),
                    "notes": q.get("notes"),
                    "expected_facts": q.get("expected_facts"),
                }

    for run_id in run_ids:
        rdir = runs_dir / run_id
        manifest = json.loads((rdir / "manifest.json").read_text(encoding="utf-8"))
        records = latest_records(read_records(rdir / "results.jsonl"))
        adir = root / "analysis" / run_id
        features: dict[str, dict[str, Any]] = {}
        if (adir / "answer_features.jsonl").exists():
            for line in (adir / "answer_features.jsonl").read_text(encoding="utf-8").splitlines():
                if line.strip():
                    f = json.loads(line)
                    features[f["record_sha256"]] = f
        # downloads: byte-identical copies
        ddir = out / "downloads" / run_id
        ddir.mkdir(parents=True, exist_ok=True)
        files = []
        for name in ("results.jsonl", "manifest.json"):
            shutil.copy2(rdir / name, ddir / name)
            files.append({"path": f"downloads/{run_id}/{name}", "bytes": (rdir / name).stat().st_size})
        if adir.exists():
            (ddir / "analysis").mkdir(exist_ok=True)
            for p in sorted(adir.iterdir()):
                if p.is_file():
                    shutil.copy2(p, ddir / "analysis" / p.name)
                    files.append({"path": f"downloads/{run_id}/analysis/{p.name}", "bytes": p.stat().st_size})
        # per-question answer files
        by_q: dict[str, dict[str, Any]] = defaultdict(lambda: {"items": {}})
        for r in records:
            item = by_q[r["question_id"]]["items"].setdefault(
                r["item_id"], {"bindings": r.get("bindings") or {}, "models": {}}
            )
            f = features.get(r["record_sha256"], {})
            item["models"].setdefault(r["model_id"], {}).setdefault(r["variant"], []).append(
                {
                    "sample_index": r["sample_index"],
                    "attempt": r.get("attempt", 0),
                    "prompt": r["rendered_prompt"],
                    "text": r.get("raw_response_text"),
                    "status": r["status"],
                    "finish_reason": r.get("finish_reason"),
                    "returned_model_version": r.get("returned_model_version"),
                    "timestamp_utc": r["timestamp_utc"],
                    "latency_ms": r.get("latency_ms"),
                    "record_sha256": r["record_sha256"],
                    "error": (r.get("error") or {}).get("message"),
                    "refusal_rules": (f.get("rules") or {}).get("refusal"),
                    "refusal_judges": (f.get("judges") or {}).get("refusal"),
                }
            )
            index["models"].setdefault(
                r["model_id"],
                {"owner": r["owner"], "provider": r["provider"], "requested_model": r["requested_model"]},
            )
            snap = (manifest.get("models") or {}).get(r["model_id"]) or {}
            if snap.get("display_name"):
                index["models"][r["model_id"]]["display_name"] = snap["display_name"]
        q_category = {r["question_id"]: r["category"] for r in records}
        for qid, payload in by_q.items():
            payload.update({"run_id": run_id, "question_id": qid})
            for item in payload["items"].values():
                for variants in item["models"].values():
                    for answers in variants.values():
                        answers.sort(key=lambda a: a["sample_index"])
            _dump(out / "data" / "questions" / run_id / f"{qid}.json", payload)
            entry = index["questions"].setdefault(
                qid, {"id": qid, "category": q_category[qid], "topic": "", "versions": {}}
            )
            entry.setdefault("runs", []).append(run_id)
        # analysis
        has_scores = (adir / "scores.json").exists()
        if has_scores:
            scores = json.loads((adir / "scores.json").read_text(encoding="utf-8"))
            leaderboard["runs"].append(run_id)
            leaderboard["scores"][run_id] = {mid: _compact_scores(m) for mid, m in scores["models"].items()}
        if (adir / "drift.json").exists():
            (out / "data" / "drift").mkdir(parents=True, exist_ok=True)
            shutil.copy2(adir / "drift.json", out / "data" / "drift" / f"{run_id}.json")
        index["runs"].append(
            {
                "run_id": run_id,
                "label": manifest.get("label"),
                "status": manifest.get("status"),
                "question_set_version": manifest.get("question_set_version"),
                "preregistration": manifest.get("preregistration"),
                "record_count": manifest.get("record_count"),
                "final_record_sha256": manifest.get("final_record_sha256"),
                "counts": manifest.get("counts"),
                "cost_usd": manifest.get("cost_usd"),
                "created_utc": manifest.get("created_utc"),
                "models": sorted({r["model_id"] for r in records}),
                "has_analysis": has_scores,
                "has_drift": (adir / "drift.json").exists(),
                "files": files,
            }
        )
    _publish_baselines(root, out, index)
    _publish_draw_tools(root, out)
    _dump(out / "data" / "index.json", index)
    _dump(out / "data" / "leaderboard.json", leaderboard)
