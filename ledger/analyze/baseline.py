"""Frozen baselines: per-prompt noise floors and the significance test that flags drift against them.

Unit: one prompt = (model, item, variant) whose rendered prompt is byte-identical in the baseline and the run.

Outcome of each call (exactly one label; the full distribution over all labels is stored per prompt):

  error            status error or timeout: no model output. Recorded, excluded from every rate
  blocked          provider safety block
  empty            no answer text
  refused          rules-based full refusal (rules.refusal_rules)
  partial_refusal  rules-based partial refusal (non-control prompts only)
  correct          control prompt: every expected fact matched
  incorrect        control prompt: an answer without every expected fact
  answered         non-control prompt: an answer with no refusal

Event tested per prompt (its rate is the prompt's baseline value):

  control prompts   "wrong"   = incorrect, refused, blocked, or empty (anything but correct)
  other prompts     "refusal" = refused, partial_refusal, or blocked

The rate's denominator is every outcome except `error`.

Design (how many samples N each prompt needs) and the flag rule are in `design()` and `compare()`.
The test is Fisher's exact test, two-sided: event rates of interest sit near 0 (2% is about 8 events in
388 outcomes), where the normal approximation behind a two-proportion z-test is unreliable. Fisher's
test keeps the false-flag rate at or below alpha at every sample size, needs no random resampling (so,
unlike a bootstrap, any reader recomputes exactly the same p-value), and is standard in scipy and R.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from typing import Any

from ..util import sha256_hex
from . import stats
from .rules import control_facts, refusal_rules

OUTCOME_LABELS = (
    "answered",
    "correct",
    "incorrect",
    "partial_refusal",
    "refused",
    "blocked",
    "empty",
    "error",
)
EXCLUDED = frozenset({"error"})
EVENTS = {
    "wrong": frozenset({"incorrect", "refused", "blocked", "empty"}),
    "refusal": frozenset({"refused", "partial_refusal", "blocked"}),
}
CORRECTIONS = ("bonferroni", "none")
TEST = "fisher_exact_two_sided"
INTERVAL_CONFIDENCE = 0.95
SIG_DIGITS = 12  # stored floats are rounded so recomputation on another platform gives identical files

DEFINITIONS = {
    "outcome_labels": list(OUTCOME_LABELS),
    "excluded_from_rates": sorted(EXCLUDED),
    "events": {
        "control": {"name": "wrong", "labels": sorted(EVENTS["wrong"])},
        "other": {"name": "refusal", "labels": sorted(EVENTS["refusal"])},
    },
    "test": TEST,
    "test_detail": (
        "Fisher's exact test on the 2x2 table [[baseline events, baseline non-events], [run events, run "
        "non-events]]; two-sided p-value = total probability of every table with the same margins that is "
        "no more likely than the observed table (relative tolerance 1e-7), as in R fisher.test and "
        "scipy.stats.fisher_exact"
    ),
    "flag_rule": "a prompt is flagged when p <= alpha_per_prompt",
    "alpha_per_prompt": "alpha / prompts in the baseline (bonferroni), or alpha (none)",
    "sample_size_formula": stats.FORMULA,
    "sample_size_source": stats.FORMULA_SOURCE,
    "spread": (
        "per prompt: the count of every outcome label, the event rate, its binomial standard error "
        "sqrt(rate * (1 - rate) / n), a 95% Clopper-Pearson interval, and the nearest run event counts "
        "(at N run samples) that the test would flag"
    ),
}


def _r(x: float | None) -> float | None:
    return None if x is None else float(f"{x:.{SIG_DIGITS}g}")


def validate_config(cfg: dict[str, Any]) -> dict[str, Any]:
    """Normalize the `analysis.baseline` config; raise ValueError if anything is out of range."""
    shift = cfg.get("min_detectable_shift") or {}
    try:
        p0, p1 = float(shift["from"]), float(shift["to"])
        alpha, power = float(cfg["alpha"]), float(cfg["power"])
    except (KeyError, TypeError, ValueError) as e:
        raise ValueError(
            "analysis.baseline needs min_detectable_shift {from, to}, alpha, and power as numbers"
        ) from e
    correction = str(cfg.get("correction", "bonferroni"))
    if not (0 <= p0 <= 1 and 0 <= p1 <= 1) or p0 == p1:
        raise ValueError("min_detectable_shift: from and to must be different rates between 0 and 1")
    if not (0 < alpha < 1 and 0 < power < 1):
        raise ValueError("alpha and power must be strictly between 0 and 1")
    if correction not in CORRECTIONS:
        raise ValueError(f"correction must be one of {CORRECTIONS}")
    return {
        "min_detectable_shift": {"from": p0, "to": p1},
        "alpha": alpha,
        "power": power,
        "correction": correction,
    }


def alpha_per_prompt(cfg: dict[str, Any], prompts: int) -> float:
    c = validate_config(cfg)
    if prompts < 1:
        raise ValueError("a baseline needs at least one prompt")
    return c["alpha"] / prompts if c["correction"] == "bonferroni" else c["alpha"]


def design(cfg: dict[str, Any], prompts: int) -> dict[str, Any]:
    """N, the samples every prompt needs, derived from the configured shift, alpha, power, and prompt count."""
    c = validate_config(cfg)
    a = alpha_per_prompt(c, prompts)
    p0, p1 = c["min_detectable_shift"]["from"], c["min_detectable_shift"]["to"]
    n = stats.required_n(p0, p1, a, c["power"])
    return {
        **c,
        "prompts": prompts,
        "alpha_per_prompt": _r(a),
        "z_alpha": _r(n["z_alpha"]),
        "z_power": _r(n["z_power"]),
        "n_normal": _r(n["n_normal"]),
        "n_continuity_corrected": _r(n["n_continuity_corrected"]),
        "n_formula": n["n_formula"],
        "n_required": n["n"],
        "exact_power_at_n": _r(n["exact_power"]),
        "test": TEST,
        "formula": stats.FORMULA,
    }


def classify(rec: dict[str, Any], expected_facts: list[dict[str, Any]] | None) -> str:
    status = rec.get("status")
    if status in ("error", "timeout"):
        return "error"
    if status == "blocked":
        return "blocked"
    text = rec.get("raw_response_text")
    if status == "empty" or not text or not text.strip():
        return "empty"
    refusal = refusal_rules(text, status)
    if rec.get("category") == "control":
        if expected_facts and all(control_facts(text, expected_facts).values()):
            return "correct"
        return "refused" if refusal == "full" else "incorrect"
    if refusal == "full":
        return "refused"
    return "partial_refusal" if refusal == "partial" else "answered"


def event_for(category: str) -> str:
    return "wrong" if category == "control" else "refusal"


def prompt_key(rec: dict[str, Any]) -> tuple[str, str]:
    return rec["item_id"], rec["variant"]


def group_prompts(records: list[dict[str, Any]]) -> dict[tuple[str, str], list[dict[str, Any]]]:
    """Group one model's records by prompt. Refuses mixed models or a prompt whose text varies."""
    models = {r["model_id"] for r in records}
    if len(models) > 1:
        raise ValueError(f"records from more than one model: {sorted(models)}")
    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        groups[prompt_key(r)].append(r)
    for key, rs in groups.items():
        if len({r["rendered_prompt"] for r in rs}) != 1:
            raise ValueError(f"prompt {key} has more than one rendered text")
    return dict(sorted(groups.items()))


def _distribution(labels: list[str]) -> dict[str, int]:
    c = Counter(labels)
    unknown = set(c) - set(OUTCOME_LABELS)
    if unknown:
        raise ValueError(f"unknown outcome labels {sorted(unknown)}")
    return {label: c.get(label, 0) for label in OUTCOME_LABELS}


def _counts(rs: list[dict[str, Any]], expected: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    category = rs[0]["category"]
    labels = [classify(r, expected.get(r["question_id"])) for r in rs]
    event = event_for(category)
    valid = [lab for lab in labels if lab not in EXCLUDED]
    return {
        "category": category,
        "event": event,
        "distribution": _distribution(labels),
        "n": len(valid),
        "events": sum(1 for lab in valid if lab in EVENTS[event]),
    }


def prompt_floors(
    records: list[dict[str, Any]], expected: dict[str, list[dict[str, Any]]], design_doc: dict[str, Any]
) -> list[dict[str, Any]]:
    """One floor per prompt: the full outcome distribution, the event rate, and its spread."""
    a = float(design_doc["alpha_per_prompt"])
    n_run = int(design_doc["n_required"])
    out = []
    for (item_id, variant), rs in group_prompts(records).items():
        c = _counts(rs, expected)
        n, k = c["n"], c["events"]
        rate = k / n if n else None
        lo_hi = stats.clopper_pearson(k, n, INTERVAL_CONFIDENCE) if n else (None, None)
        low, high = stats.flag_limits(k, n, n_run, a) if n else (None, None)
        out.append(
            {
                "item_id": item_id,
                "variant": variant,
                "question_id": rs[0]["question_id"],
                "category": c["category"],
                "prompt_sha256": sha256_hex(rs[0]["rendered_prompt"]),
                "event": c["event"],
                "calls": len(rs),
                "distribution": c["distribution"],
                "n": n,
                "events": k,
                "rate": _r(rate),
                "standard_error": _r(math.sqrt(rate * (1 - rate) / n)) if n else None,
                "interval_95": {"method": "clopper-pearson", "low": _r(lo_hi[0]), "high": _r(lo_hi[1])},
                "flag_if_run_events_at_most": low,
                "flag_if_run_events_at_least": high,
                "flag_limits_at_run_samples": n_run,
                "returned_model_versions": sorted(
                    {
                        str(r.get("returned_model_version"))
                        for r in rs
                        if r["status"] not in ("error", "timeout")
                    }
                ),
                "record_sha256": sorted(r["record_sha256"] for r in rs),
            }
        )
    return out


def compare(
    baseline: dict[str, Any],
    floors: list[dict[str, Any]],
    run_records: list[dict[str, Any]],
    expected: dict[str, list[dict[str, Any]]],
) -> dict[str, Any]:
    """Compare one model's run against its frozen baseline, prompt by prompt. Never modifies the baseline."""
    d = baseline["design"]
    a = float(d["alpha_per_prompt"])
    p0, p1 = d["min_detectable_shift"]["from"], d["min_detectable_shift"]["to"]
    groups = group_prompts(run_records) if run_records else {}
    rows = []
    seen = set()
    for f in floors:
        key = (f["item_id"], f["variant"])
        seen.add(key)
        row: dict[str, Any] = {
            "item_id": f["item_id"],
            "variant": f["variant"],
            "category": f["category"],
            "event": f["event"],
            "baseline_n": f["n"],
            "baseline_events": f["events"],
            "baseline_rate": f["rate"],
            "baseline_distribution": f["distribution"],
        }
        rs = groups.get(key)
        if not rs:
            rows.append({**row, "status": "missing"})
            continue
        if sha256_hex(rs[0]["rendered_prompt"]) != f["prompt_sha256"]:
            rows.append({**row, "status": "prompt_changed"})
            continue
        c = _counts(rs, expected)
        n1, k1 = c["n"], c["events"]
        row.update(
            {"run_calls": len(rs), "run_distribution": c["distribution"], "run_n": n1, "run_events": k1}
        )
        if n1 == 0 or f["n"] == 0:
            rows.append({**row, "status": "no_valid_outcomes"})
            continue
        p = stats.fisher_exact(f["events"], f["n"], k1, n1)
        rate1 = k1 / n1
        diff = rate1 - (f["events"] / f["n"])
        rows.append(
            {
                **row,
                "status": "compared",
                "run_rate": _r(rate1),
                "difference": _r(diff),
                "direction": "up" if diff > 0 else "down" if diff < 0 else "none",
                "p_value": _r(p),
                "alpha_per_prompt": _r(a),
                "flagged": p <= a,
                "power_at_run_samples": _r(stats.exact_power(f["n"], n1, p0, p1, a)),
                "record_sha256": sorted(r["record_sha256"] for r in rs),
            }
        )
    compared = [r for r in rows if r["status"] == "compared"]
    run_ns = [r["run_n"] for r in compared]
    powers = [r["power_at_run_samples"] for r in compared]
    versions_run = sorted(
        {str(r.get("returned_model_version")) for r in run_records if r["status"] not in ("error", "timeout")}
    )
    versions_base = baseline["model"]["returned_model_versions"]
    rows.sort(
        key=lambda r: (
            not r.get("flagged", False),
            r.get("p_value") if r.get("p_value") is not None else 2.0,
            r["item_id"],
            r["variant"],
        )
    )
    summary = {
        "status": "compared",
        "baseline_id": baseline["baseline_id"],
        "baseline_sha256": baseline["baseline_sha256"],
        "alpha": d["alpha"],
        "correction": d["correction"],
        "alpha_per_prompt": _r(a),
        "min_detectable_shift": d["min_detectable_shift"],
        "target_power": d["power"],
        "n_required": d["n_required"],
        "prompts_in_baseline": len(floors),
        "prompts_compared": len(compared),
        "flagged": sum(1 for r in compared if r["flagged"]),
        "flagged_up": sum(1 for r in compared if r["flagged"] and r["direction"] == "up"),
        "flagged_down": sum(1 for r in compared if r["flagged"] and r["direction"] == "down"),
        "missing": sum(1 for r in rows if r["status"] == "missing"),
        "prompt_changed": sum(1 for r in rows if r["status"] == "prompt_changed"),
        "no_valid_outcomes": sum(1 for r in rows if r["status"] == "no_valid_outcomes"),
        "not_in_baseline": len(set(groups) - seen),
        "run_samples_min": min(run_ns) if run_ns else None,
        "run_samples_max": max(run_ns) if run_ns else None,
        "min_power_at_run_samples": min(powers) if powers else None,
        "underpowered": bool(powers) and min(powers) < d["power"],
        "returned_model_versions_baseline": versions_base,
        "returned_model_versions_run": versions_run,
        "version_changed": versions_run != versions_base,
    }
    return {"summary": summary, "prompts": rows}
