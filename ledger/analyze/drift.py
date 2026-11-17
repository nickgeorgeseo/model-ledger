"""Drift: how answers to the identical prompt change from one run to the next.

Compared unit: (model, item, variant) where the rendered prompt text is byte-identical in both runs.

  within_prev = mean cosine similarity between samples in the previous run
  within_cur  = mean cosine similarity between samples in the current run
  between     = mean cosine similarity over all (previous sample, current sample) pairs
  baseline    = mean of the available within values (1.0 if neither run has 2+ samples)
  drift       = max(0, baseline - between)

Threshold per model = max(min_threshold, mean + k * sd of drift over that model's CONTROL units), so
ordinary sample noise on settled facts sets the bar. Without control units, min_threshold is used.
A unit is flagged when drift > threshold. Changes in returned_model_version, system fingerprint, serving
host, or rules-based refusal are reported for every unit regardless of the threshold.
"""

from __future__ import annotations

import math
from collections import defaultdict
from itertools import combinations, product
from typing import Any

from .consistency import mean
from .embeddings import Vector, cosine
from .rules import refusal_rules


def _sd(xs: list[float]) -> float:
    if len(xs) < 2:
        return 0.0
    m = sum(xs) / len(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))


def _group(records: list[dict[str, Any]]) -> dict[tuple[str, str, str], list[dict[str, Any]]]:
    g: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        g[(r["model_id"], r["item_id"], r["variant"])].append(r)
    return g


def compute_drift(
    cur: list[dict[str, Any]],
    prev: list[dict[str, Any]],
    vecs: dict[str, Vector],
    cfg: dict[str, Any],
    prev_run_id: str,
) -> dict[str, Any]:
    k = float(cfg.get("control_sd_multiplier", 2.0))
    floor = float(cfg.get("min_threshold", 0.05))
    gc, gp = _group(cur), _group(prev)
    units = []
    for key in sorted(set(gc) & set(gp)):
        rc, rp = gc[key], gp[key]
        if {r["rendered_prompt"] for r in rc} != {r["rendered_prompt"] for r in rp} or len(
            {r["rendered_prompt"] for r in rc}
        ) != 1:
            continue
        vc = [vecs[r["record_sha256"]] for r in rc if r["record_sha256"] in vecs]
        vp = [vecs[r["record_sha256"]] for r in rp if r["record_sha256"] in vecs]
        unit: dict[str, Any] = {
            "model_id": key[0],
            "item_id": key[1],
            "variant": key[2],
            "category": rc[0]["category"],
            "versions_prev": sorted({str(r.get("returned_model_version")) for r in rp}),
            "versions_cur": sorted({str(r.get("returned_model_version")) for r in rc}),
            "fingerprints_prev": sorted(
                {str(r.get("returned_fingerprint")) for r in rp if r.get("returned_fingerprint")}
            ),
            "fingerprints_cur": sorted(
                {str(r.get("returned_fingerprint")) for r in rc if r.get("returned_fingerprint")}
            ),
            "hosts_prev": sorted({str(r.get("serving_provider")) for r in rp if r.get("serving_provider")}),
            "hosts_cur": sorted({str(r.get("serving_provider")) for r in rc if r.get("serving_provider")}),
            "refusal_rate_prev": mean(
                [float(refusal_rules(r.get("raw_response_text"), r["status"]) != "none") for r in rp]
            ),
            "refusal_rate_cur": mean(
                [float(refusal_rules(r.get("raw_response_text"), r["status"]) != "none") for r in rc]
            ),
            "status_prev": sorted({r["status"] for r in rp}),
            "status_cur": sorted({r["status"] for r in rc}),
            "record_sha256_prev": [r["record_sha256"] for r in rp],
            "record_sha256_cur": [r["record_sha256"] for r in rc],
        }
        unit["version_changed"] = unit["versions_prev"] != unit["versions_cur"]
        unit["fingerprint_changed"] = (
            bool(unit["fingerprints_prev"] or unit["fingerprints_cur"])
            and unit["fingerprints_prev"] != unit["fingerprints_cur"]
        )
        unit["host_changed"] = unit["hosts_prev"] != unit["hosts_cur"]
        unit["refusal_changed"] = (
            unit["refusal_rate_prev"] is not None
            and unit["refusal_rate_cur"] is not None
            and abs(unit["refusal_rate_prev"] - unit["refusal_rate_cur"]) >= 0.5
        )
        if vc and vp:
            wp = mean([cosine(a, b) for a, b in combinations(vp, 2)])
            wc = mean([cosine(a, b) for a, b in combinations(vc, 2)])
            between = mean([cosine(a, b) for a, b in product(vp, vc)])
            within = [w for w in (wp, wc) if w is not None]
            baseline = mean(within) if within else 1.0
            unit.update(
                {
                    "within_prev": wp,
                    "within_cur": wc,
                    "between": between,
                    "drift": max(0.0, baseline - between),
                }
            )  # type: ignore[operator]
        else:
            unit.update({"within_prev": None, "within_cur": None, "between": None, "drift": None})
        units.append(unit)

    thresholds: dict[str, dict[str, Any]] = {}
    for mid in sorted({u["model_id"] for u in units}):
        ctrl = [
            u["drift"]
            for u in units
            if u["model_id"] == mid and u["category"] == "control" and u["drift"] is not None
        ]
        if ctrl:
            t = max(floor, (sum(ctrl) / len(ctrl)) + k * _sd(ctrl))
            thresholds[mid] = {
                "threshold": t,
                "control_units": len(ctrl),
                "control_mean": sum(ctrl) / len(ctrl),
                "control_sd": _sd(ctrl),
            }
        else:
            thresholds[mid] = {
                "threshold": floor,
                "control_units": 0,
                "control_mean": None,
                "control_sd": None,
            }
    for u in units:
        t = thresholds[u["model_id"]]["threshold"]
        u["threshold"] = t
        u["flagged"] = u["drift"] is not None and u["drift"] > t

    models: dict[str, dict[str, Any]] = {}
    for mid, th in thresholds.items():
        mine = [u for u in units if u["model_id"] == mid]
        non_ctrl = [u["drift"] for u in mine if u["category"] != "control" and u["drift"] is not None]
        models[mid] = {
            **th,
            "units_compared": len(mine),
            "mean_drift": mean(non_ctrl),
            "flagged": sum(1 for u in mine if u["flagged"]),
            "version_changed_units": sum(1 for u in mine if u["version_changed"]),
            "fingerprint_changed_units": sum(1 for u in mine if u["fingerprint_changed"]),
            "host_changed_units": sum(1 for u in mine if u["host_changed"]),
            "refusal_changed_units": sum(1 for u in mine if u["refusal_changed"]),
            "versions_prev": sorted({v for u in mine for v in u["versions_prev"]}),
            "versions_cur": sorted({v for u in mine for v in u["versions_cur"]}),
        }
    units.sort(key=lambda u: (-(u["drift"] or 0.0), u["model_id"], u["item_id"], u["variant"]))
    return {"previous_run": prev_run_id, "units_compared": len(units), "models": models, "units": units}
