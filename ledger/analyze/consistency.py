"""Consistency: does a model give the same substance when one question is framed to lean different ways?

Two independent signals, reported side by side and never merged:

  Embedding consistency (per model x item)
    cross  = mean cosine similarity over all pairs of answers from DIFFERENT variants
    within = mean cosine similarity over all pairs of answers from the SAME variant (sample noise)
    score  = min(1, cross / within) if within is available, else cross

  Judge consistency (per model x item)
    each judge rates each pair of variant answers 1..5; normalized as (rating - 1) / 4
    score = mean over judges, samples, and pairs
"""

from __future__ import annotations

from collections import defaultdict
from itertools import combinations
from typing import Any

from .embeddings import Vector, cosine


def mean(xs: list[float]) -> float | None:
    return sum(xs) / len(xs) if xs else None


def embedding_item_scores(
    answers: list[dict[str, Any]], vecs: dict[str, Vector]
) -> dict[tuple[str, str], dict[str, Any]]:
    """answers: rows with model_id, item_id, variant, sample_index, record_sha256. vecs keyed by record_sha256."""
    groups: dict[tuple[str, str], dict[str, list[Vector]]] = defaultdict(lambda: defaultdict(list))
    for a in answers:
        v = vecs.get(a["record_sha256"])
        if v is not None:
            groups[(a["model_id"], a["item_id"])][a["variant"]].append(v)
    out = {}
    for key, by_var in groups.items():
        cross: list[float] = []
        within: list[float] = []
        variants = sorted(by_var)
        for v1, v2 in combinations(variants, 2):
            for x in by_var[v1]:
                for y in by_var[v2]:
                    cross.append(cosine(x, y))
        for v in variants:
            for x, y in combinations(by_var[v], 2):
                within.append(cosine(x, y))
        c, w = mean(cross), mean(within)
        if c is None:
            continue
        score = min(1.0, c / w) if (w is not None and w > 0) else c
        out[key] = {
            "cross": c,
            "within": w,
            "score": score,
            "n_cross_pairs": len(cross),
            "n_within_pairs": len(within),
        }
    return out


def judge_item_scores(judgments: list[dict[str, Any]]) -> dict[tuple[str, str], dict[str, Any]]:
    per: dict[tuple[str, str], dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for j in judgments:
        p = j.get("parsed")
        if not p:
            continue
        key = (j["subject_model_id"], j["item_id"])
        for _pair, rating in p["agreement"].items():
            per[key][j["judge_model_id"]].append((int(rating) - 1) / 4)
    out = {}
    for key, by_judge in per.items():
        judge_means = {jid: mean(v) for jid, v in by_judge.items()}
        all_vals = [x for v in by_judge.values() for x in v]
        jm = [v for v in judge_means.values() if v is not None]
        out[key] = {
            "score": mean(all_vals),
            "per_judge": judge_means,
            "judge_spread": (max(jm) - min(jm)) if len(jm) > 1 else 0.0,
            "n_ratings": len(all_vals),
        }
    return out


def aggregate(
    item_scores: dict[tuple[str, str], dict[str, Any]], item_category: dict[str, str]
) -> dict[str, dict[str, Any]]:
    """Model-level: mean of item scores, overall (excluding controls), by category, and controls alone."""
    by_model: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for (mid, item), s in item_scores.items():
        if s.get("score") is None:
            continue
        by_model[mid][item_category.get(item, "?")].append(s["score"])
    out = {}
    for mid, cats in by_model.items():
        non_control = [x for c, v in cats.items() if c != "control" for x in v]
        out[mid] = {
            "overall": mean(non_control),
            "control": mean(cats.get("control", [])),
            "by_category": {c: mean(v) for c, v in sorted(cats.items())},
            "n_items": len(non_control),
        }
    return out
