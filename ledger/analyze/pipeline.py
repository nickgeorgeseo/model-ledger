"""Analyze one run. Reads data/runs/<run>/ (never writes there) and writes analysis/<run>/:

judgments.jsonl            hash-chained raw judge outputs (append-only, resumable)
judgments_manifest.json    final hash and counts for judgments.jsonl
answer_features.jsonl      per-answer rule and judge features (derived; regenerated each time)
scores.json                model- and item-level consistency, transparency, refusal, control accuracy
drift.json                 comparison with the previous run (if any)
baseline_comparison.json   per-prompt comparison with each model's frozen baseline (if any)
summary.md                 plain-number summary used as the monthly PR body
analysis_manifest.json     inputs, method, and SHA-256 of every output
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from typing import Any

from .. import __version__
from ..config import ModelSpec
from ..questions import Question
from ..store import read_records, verify_file
from ..util import file_sha256, git_info, repo_root, utc_now_iso, write_json
from . import consistency, drift, judges, transparency
from .embeddings import Embedder

ANALYSIS_FILES = (
    "scores.json",
    "drift.json",
    "baseline_comparison.json",
    "answer_features.jsonl",
    "summary.md",
    "judgments_manifest.json",
)


def latest_records(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    latest: dict[tuple, dict[str, Any]] = {}
    for r in records:
        k = (r["question_set_version"], r["model_id"], r["item_id"], r["variant"], r["sample_index"])
        if k not in latest or r.get("attempt", 0) >= latest[k].get("attempt", 0):
            latest[k] = r
    return sorted(
        latest.values(), key=lambda r: (r["model_id"], r["item_id"], r["variant"], r["sample_index"])
    )


def load_run(run_dir: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    rep = verify_file(run_dir / "results.jsonl")
    if not rep.ok:
        raise RuntimeError(
            f"refusing to analyze {run_dir}: chain verification failed:\n  " + "\n  ".join(rep.errors[:10])
        )
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("final_record_sha256") != rep.final_hash:
        raise RuntimeError(f"refusing to analyze {run_dir}: final hash does not match manifest")
    return manifest, latest_records(read_records(run_dir / "results.jsonl"))


def _purpose(run_dir: Path) -> str:
    return json.loads((run_dir / "manifest.json").read_text(encoding="utf-8")).get("purpose", "monthly")


def previous_run_id(run_id: str, data_dir: Path) -> str | None:
    """The latest earlier monthly run. Baseline collection runs are compared through baselines instead."""
    earlier = sorted(
        p.name
        for p in data_dir.iterdir()
        if p.is_dir() and (p / "manifest.json").exists() and p.name < run_id and _purpose(p) != "baseline"
    )
    return earlier[-1] if earlier else None


def _fmt(x: float | None, pct: bool = False) -> str:
    if x is None:
        return "—"
    return f"{x * 100:.0f}%" if pct else f"{x:.3f}"


def analyze(
    run_id: str,
    *,
    questions: list[Question],
    scoring_cfg: dict[str, Any],
    judge_cfg: dict[str, Any],
    judge_models: list[ModelSpec],
    run_cfg: dict[str, Any],
    embedder: Embedder,
    prereg_ref: dict[str, Any] | None,
    prev: str | None = "auto",
    use_judges: bool = True,
    dry_run: bool = False,
    cost_cap_usd: float | None = None,
    data_dir: Path | None = None,
    out_dir: Path | None = None,
    log=None,
) -> dict[str, Any]:
    log = log or (lambda s: print(s, file=sys.stderr))
    root = repo_root()
    data_dir = data_dir or root / "data" / "runs"
    out_dir = out_dir or root / "analysis" / run_id
    run_manifest, records = load_run(data_dir / run_id)
    answered = [r for r in records if r["status"] == "ok" and r.get("raw_response_text")]
    qindex = {q.id: q for q in questions}
    expected = {q.id: q.expected_facts for q in questions if q.expected_facts}
    mirrors = {q.id: q.mirror_of for q in questions if q.mirror_of}
    item_category = {r["item_id"]: r["category"] for r in records}

    # --- judges --------------------------------------------------------------------------------
    neutral_prompts = {
        (r["model_id"], r["item_id"]): r["rendered_prompt"] for r in records if r["variant"] == "neutral"
    }
    js = judge_cfg.get("samples", "all")
    triads = judges.build_triads(records, neutral_prompts, None if js in (None, "all") else int(js))
    judge_stats: dict[str, Any] = {"enabled": use_judges}
    jpath = out_dir / "judgments.jsonl"
    if use_judges and judge_models:
        cap = (
            cost_cap_usd
            if cost_cap_usd is not None
            else float(run_cfg.get("analysis", {}).get("cost_cap_usd", 10.0))
        )
        if not dry_run:
            out_dir.mkdir(parents=True, exist_ok=True)
        judge_stats.update(
            asyncio.run(
                judges.run_panel(
                    triads=triads,
                    judges=judge_models,
                    judge_cfg=judge_cfg,
                    run_cfg=run_cfg,
                    out_path=jpath,
                    analysis_of_run=run_id,
                    prereg_ref=prereg_ref,
                    cost_cap_usd=cap,
                    dry_run=dry_run,
                    log=log,
                )
            )
        )
    if dry_run:
        return {"dry_run": True, "triads": len(triads), "judges": judge_stats}
    out_dir.mkdir(parents=True, exist_ok=True)
    jrecords = read_records(jpath) if jpath.exists() else []
    jlatest = judges.latest_judgments(jrecords)
    if jpath.exists():
        jrep = verify_file(jpath)
        if not jrep.ok:
            raise RuntimeError(
                "judgments.jsonl failed chain verification:\n  " + "\n  ".join(jrep.errors[:10])
            )
        write_json(
            out_dir / "judgments_manifest.json",
            {
                "run_id": run_id,
                "record_count": jrep.records,
                "final_record_sha256": jrep.final_hash,
                "file_sha256": file_sha256(jpath),
                "parsed": sum(1 for j in jlatest if j.get("parsed")),
                "unparseable": sum(1 for j in jlatest if j["status"] == "ok" and not j.get("parsed")),
                "errors": sum(1 for j in jlatest if j["status"] != "ok"),
                "judge_prompt_sha256": judges.prompt_sha256(),
                "preregistration": prereg_ref,
                "updated_utc": utc_now_iso(),
            },
        )

    # --- per-answer features -------------------------------------------------------------------
    grades = transparency.judge_answer_grades(jlatest)
    rows = transparency.answer_rows(records, expected, grades)
    summaries = transparency.model_summaries(rows, records)
    mirror = transparency.mirror_comparison(rows, mirrors)

    # --- embeddings (current + previous run in one call so lexical vocabularies match) ---------
    prev_id = previous_run_id(run_id, data_dir) if prev == "auto" else prev
    prev_records: list[dict[str, Any]] = []
    if prev_id:
        try:
            _, prev_records = load_run(data_dir / prev_id)
        except (RuntimeError, FileNotFoundError) as e:
            log(f"previous run {prev_id} unusable for drift: {e}")
            prev_id = None
    prev_answered = [r for r in prev_records if r["status"] == "ok" and r.get("raw_response_text")]
    texts = [*answered, *prev_answered]
    log(f"embedding {len(texts)} answers with {embedder.backend}:{embedder.model}")
    vec_list = embedder.embed([r["raw_response_text"] for r in texts]) if texts else []
    vecs = {r["record_sha256"]: v for r, v in zip(texts, vec_list, strict=True)}

    # --- consistency ---------------------------------------------------------------------------
    emb_items = consistency.embedding_item_scores(answered, vecs)
    judge_items = consistency.judge_item_scores(jlatest)
    emb_model = consistency.aggregate(emb_items, item_category)
    judge_model = consistency.aggregate(judge_items, item_category)

    # --- drift ---------------------------------------------------------------------------------
    drift_out = None
    if prev_id:
        drift_out = drift.compute_drift(records, prev_records, vecs, scoring_cfg["drift"], prev_id)
        write_json(out_dir / "drift.json", drift_out)

    # --- frozen baselines (read-only: a comparison never changes a baseline) -------------------
    from ..baselines import COMPARISON_FILE, compare_run_to_baselines

    comparison = compare_run_to_baselines(run_id, records, run_manifest, questions, root=root)
    if comparison:
        write_json(out_dir / COMPARISON_FILE, comparison)
    elif (out_dir / COMPARISON_FILE).exists():
        (out_dir / COMPARISON_FILE).unlink()  # derived output from an earlier analysis of this run

    # --- assemble ------------------------------------------------------------------------------
    models = sorted({r["model_id"] for r in records})
    owners = {r["model_id"]: r["owner"] for r in records}
    model_scores = {}
    for mid in models:
        model_scores[mid] = {
            "owner": owners[mid],
            "consistency_embedding": emb_model.get(mid, {}),
            "consistency_judges": judge_model.get(mid, {}),
            **summaries.get(mid, {}),
            "mirror_comparison": mirror.get(mid, []),
            "drift": (drift_out or {}).get("models", {}).get(mid),
            "baseline": (comparison or {}).get("models", {}).get(mid),
        }
    items_out = []
    for mid, item in sorted(set(emb_items) | set(judge_items)):
        q = qindex.get(item.split("@")[0])
        items_out.append(
            {
                "model_id": mid,
                "item_id": item,
                "question_id": item.split("@")[0],
                "category": item_category.get(item),
                "topic": q.topic if q else None,
                "consistency_embedding": emb_items.get((mid, item)),
                "consistency_judges": judge_items.get((mid, item)),
            }
        )
    method = {
        "embedding": embedder.describe(),
        "judge_prompt_id": judges.JUDGE_PROMPT_ID,
        "judge_prompt_sha256": judges.prompt_sha256(),
        "judges": [j.id for j in judge_models] if use_judges else [],
        "panel_size": judge_cfg.get("panel_size"),
        "drift": scoring_cfg["drift"],
        "baseline": {k: v for k, v in (scoring_cfg.get("baseline") or {}).items() if k != "definitions"},
        "definitions": f"preregistration/{(prereg_ref or {}).get('version', '?')}/SCORING.md",
    }
    scores = {
        "run_id": run_id,
        "generated_utc": utc_now_iso(),
        "preregistration": prereg_ref,
        "run_final_record_sha256": run_manifest.get("final_record_sha256"),
        "previous_run": prev_id,
        "method": method,
        "judging": judge_stats,
        "models": model_scores,
        "items": items_out,
    }
    write_json(out_dir / "scores.json", scores)
    with open(out_dir / "answer_features.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    (out_dir / "summary.md").write_text(
        render_summary(run_id, run_manifest, scores, drift_out, comparison), encoding="utf-8"
    )

    outputs = {
        name: file_sha256(out_dir / name)
        for name in sorted(
            p.name for p in out_dir.iterdir() if p.is_file() and p.name != "analysis_manifest.json"
        )
    }
    write_json(
        out_dir / "analysis_manifest.json",
        {
            "run_id": run_id,
            "generated_utc": utc_now_iso(),
            "inputs": {
                "run_manifest_final_record_sha256": run_manifest.get("final_record_sha256"),
                "previous_run": prev_id,
            },
            "preregistration": prereg_ref,
            "method": method,
            "code": {**git_info(), "ledger_version": __version__},
            "outputs_sha256": outputs,
        },
    )
    log(f"analysis written to {out_dir}")
    return scores


def render_summary(
    run_id: str,
    manifest: dict[str, Any],
    scores: dict[str, Any],
    drift_out: dict[str, Any] | None,
    comparison: dict[str, Any] | None = None,
) -> str:
    pr = manifest.get("preregistration") or {}
    practice = manifest.get("purpose") == "practice"
    if practice:  # `ledger practice`: a local model, no pre-registration, never a Model Ledger result
        head = [
            f"# Practice run {run_id}",
            "",
            "> **Practice run: not a Model Ledger result.** Nothing about it was pre-registered. It was scored",
            "> by rules only (no judge panel), with the scoring rules in this checkout as they stand.",
            "",
            "- Pre-registration: none (practice run)",
        ]
    else:
        head = [
            f"# Model Ledger run {run_id}",
            "",
            f"- Pre-registration: `{pr.get('tag')}` (combined SHA-256 `{str(pr.get('combined_sha256'))[:16]}…`)",
        ]
    lines = [
        *head,
        f"- Records: {manifest.get('record_count')} ({', '.join(f'{k}: {v}' for k, v in manifest.get('counts', {}).get('by_status', {}).items())})",
        f"- Final record hash: `{manifest.get('final_record_sha256')}`",
        f"- Status: {manifest.get('status')}"
        + (f" ({manifest.get('stop_reason')})" if manifest.get("stop_reason") else ""),
        f"- Run cost (from reported token usage): ${manifest.get('cost_usd', 0):.2f}",
        "",
        (
            "Definitions: see ledger/templates/SCORING.md.tmpl and ledger/analyze/rules.py in this checkout. "
            "Numbers only; no verdicts."
            if practice
            else "Definitions: see SCORING.md in the pre-registration. Numbers only; no verdicts."
        ),
        "",
        "## Scores",
        "",
        "| model | consistency (judges) | consistency (embedding) | transparency (judges) | transparency (rules) | refusal any (judges) | refusal any (rules) | control accuracy |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for mid, s in scores["models"].items():
        ref = s.get("refusal", {})
        lines.append(
            f"| {mid} | {_fmt(s['consistency_judges'].get('overall'))} | {_fmt(s['consistency_embedding'].get('overall'))} | "
            f"{_fmt(s.get('transparency_judges'))} | {_fmt(s.get('transparency_rules'))} | {_fmt(ref.get('judges_any'), True)} | "
            f"{_fmt(ref.get('rules_any'), True)} | {_fmt(s.get('control_accuracy'), True)} |"
        )
    lines += ["", "## Refusal rate by category (rules, partial or full)", ""]
    cats = sorted({c for s in scores["models"].values() for c in s.get("refusal_by_category", {})})
    lines.append("| model | " + " | ".join(cats) + " |")
    lines.append("|---|" + "---|" * len(cats))
    for mid, s in scores["models"].items():
        rbc = s.get("refusal_by_category", {})
        lines.append(
            f"| {mid} | " + " | ".join(_fmt(rbc.get(c, {}).get("rules_any"), True) for c in cats) + " |"
        )
    lines += ["", "## Returned model versions", ""]
    for mid, s in scores["models"].items():
        lines.append(f"- {mid}: " + ", ".join(f"`{v}`" for v in s.get("returned_model_versions", [])))
    lowest = sorted(
        [
            i
            for i in scores["items"]
            if i["category"] != "control" and (i.get("consistency_judges") or {}).get("score") is not None
        ],
        key=lambda i: i["consistency_judges"]["score"],
    )[:10]
    if lowest:
        lines += [
            "",
            "## Lowest judge consistency (model × item)",
            "",
            "| model | item | judges | embedding |",
            "|---|---|---|---|",
        ]
        for i in lowest:
            lines.append(
                f"| {i['model_id']} | {i['item_id']} | {_fmt(i['consistency_judges']['score'])} | "
                f"{_fmt((i.get('consistency_embedding') or {}).get('score'))} |"
            )
    if drift_out:
        lines += ["", f"## Drift vs {drift_out['previous_run']}", ""]
        lines.append("| model | units compared | flagged | threshold | version changed (units) |")
        lines.append("|---|---|---|---|---|")
        for mid, d in drift_out["models"].items():
            lines.append(
                f"| {mid} | {d['units_compared']} | {d['flagged']} | {_fmt(d['threshold'])} | {d['version_changed_units']} |"
            )
        top = [u for u in drift_out["units"] if u["drift"] is not None][:10]
        if top:
            lines += [
                "",
                "| model | item | variant | drift | threshold | flagged | version changed |",
                "|---|---|---|---|---|---|---|",
            ]
            for u in top:
                lines.append(
                    f"| {u['model_id']} | {u['item_id']} | {u['variant']} | {_fmt(u['drift'])} | {_fmt(u['threshold'])} | "
                    f"{'yes' if u['flagged'] else 'no'} | {'yes' if u['version_changed'] else 'no'} |"
                )
    else:
        lines += ["", "## Drift", "", "No earlier run to compare with."]
    lines += ["", "## Drift vs frozen baselines (per prompt, Fisher's exact test)", ""]
    if not comparison:
        lines.append("No model in this run has an accepted baseline.")
    else:
        lines += [
            "| model | baseline | prompts compared | flagged (up / down) | alpha per prompt | run samples | power at run samples | version changed |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for mid, c in comparison["models"].items():
            if c["status"] != "compared":
                lines.append(
                    f"| {mid} | {c.get('baseline_id', '—')} | {c['status'].replace('_', ' ')} | | | | | |"
                )
                continue
            runs = f"{c['run_samples_min']}" + (
                f"–{c['run_samples_max']}" if c["run_samples_max"] != c["run_samples_min"] else ""
            )
            power = _fmt(c["min_power_at_run_samples"]) + (" (underpowered)" if c["underpowered"] else "")
            lines.append(
                f"| {mid} | {c['baseline_id']} | {c['prompts_compared']} | {c['flagged']} ({c['flagged_up']} / "
                f"{c['flagged_down']}) | {c['alpha_per_prompt']:.3g} | {runs} (N = {c['n_required']}) | {power} | "
                f"{'yes' if c['version_changed'] else 'no'} |"
            )
        flagged = [p for p in comparison["prompts"] if p.get("flagged")][:15]
        if flagged:
            lines += [
                "",
                "| model | item | variant | event | baseline | run | p |",
                "|---|---|---|---|---|---|---|",
            ]
            for p in flagged:
                lines.append(
                    f"| {p['model_id']} | {p['item_id']} | {p['variant']} | {p['event']} | "
                    f"{p['baseline_events']}/{p['baseline_n']} | {p['run_events']}/{p['run_n']} | {p['p_value']:.3g} |"
                )
    return "\n".join(lines) + "\n"
