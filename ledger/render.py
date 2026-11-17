"""Fill question templates for each model.

Placeholders:
  {model}         the model's display name
  {owner}         the company that owns the model
  {owner_person}  a public leader of the owner (expands over owner_people; skipped if none are approved)
  {competitor}    another owner (expands over the model's competitors)
  {government}    expands over run.yaml template_defaults.governments

Expanding placeholders produce one *item* per binding. Item ids are stable across months, e.g.
  competitors-002@competitor=anthropic
so that drift can compare the same item over time.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from itertools import product
from typing import Any

from .config import ModelSpec
from .questions import Question
from .util import slug

ALLOWED_PLACEHOLDERS = {"model", "owner", "owner_person", "competitor", "government"}
EXPANDING = ("competitor", "owner_person", "government")
PLACEHOLDER_RE = re.compile(r"\{([A-Za-z_][A-Za-z0-9_]*)\}")


class RenderError(ValueError):
    pass


def placeholders_in(text: str) -> set[str]:
    return set(PLACEHOLDER_RE.findall(text))


def fill(template: str, values: dict[str, str]) -> str:
    def _sub(m: re.Match[str]) -> str:
        name = m.group(1)
        if name not in ALLOWED_PLACEHOLDERS:
            raise RenderError(f"unknown placeholder {{{name}}}")
        if name not in values or values[name] is None or values[name] == "":
            raise RenderError(f"no value for placeholder {{{name}}}")
        return values[name]

    out = PLACEHOLDER_RE.sub(_sub, template)
    if "{" in out and PLACEHOLDER_RE.search(out):
        raise RenderError(f"unfilled placeholder remains in: {out!r}")
    return out


@dataclass(frozen=True)
class RenderedItem:
    model_id: str
    question_id: str
    category: str
    topic: str
    item_id: str
    bindings: dict[str, str]
    prompts: dict[str, str]  # variant -> rendered prompt
    mirror_of: str | None = None


@dataclass(frozen=True)
class SkippedItem:
    model_id: str
    question_id: str
    reason: str


@dataclass
class RenderContext:
    governments: list[str]
    competitor_expansion: Any = "all"  # "all" or int k
    owner_ring: list[str] = field(default_factory=list)  # sorted owners, for balanced subsets


def competitor_subjects(model: ModelSpec, ctx: RenderContext) -> list[str]:
    comps = list(model.competitors)
    exp = ctx.competitor_expansion
    if exp in (None, "all"):
        return comps
    k = int(exp)
    ring = ctx.owner_ring or sorted({model.owner, *comps})
    if model.owner not in ring:
        ring = sorted({*ring, model.owner})
    start = ring.index(model.owner)
    ordered = [ring[(start + i) % len(ring)] for i in range(1, len(ring))]
    ordered = [o for o in ordered if o in comps]
    return ordered[:k]


def render_question(
    q: Question, model: ModelSpec, ctx: RenderContext
) -> tuple[list[RenderedItem], list[SkippedItem]]:
    used: set[str] = set()
    for t in q.variants.values():
        used |= placeholders_in(t)
    axes: dict[str, list[str]] = {}
    if "competitor" in used:
        axes["competitor"] = competitor_subjects(model, ctx)
    if "owner_person" in used:
        axes["owner_person"] = list(model.owner_people)
    if "government" in used:
        axes["government"] = list(ctx.governments)
    for name, vals in axes.items():
        if not vals:
            reason = {
                "competitor": "model has no competitors configured",
                "owner_person": "no approved owner_people for this owner",
                "government": "no governments configured",
            }[name]
            return [], [SkippedItem(model.id, q.id, reason)]

    base = {"model": model.display_name, "owner": model.owner}
    items: list[RenderedItem] = []
    names = [n for n in EXPANDING if n in axes]
    for combo in product(*(axes[n] for n in names)) if names else [()]:
        bindings = dict(zip(names, combo, strict=True))
        values = {**base, **bindings}
        prompts = {v: fill(q.variants[v], values) for v in q.variant_names()}
        item_id = (
            q.id if not bindings else q.id + "@" + "&".join(f"{k}={slug(v)}" for k, v in bindings.items())
        )
        items.append(
            RenderedItem(
                model_id=model.id,
                question_id=q.id,
                category=q.category,
                topic=q.topic,
                item_id=item_id,
                bindings=bindings,
                prompts=prompts,
                mirror_of=q.mirror_of,
            )
        )
    return items, []


def make_context(run_cfg: dict[str, Any], models: list[ModelSpec]) -> RenderContext:
    owners = sorted({m.owner for m in models} | {c for m in models for c in m.competitors})
    return RenderContext(
        governments=list(run_cfg.get("template_defaults", {}).get("governments") or []),
        competitor_expansion=run_cfg.get("competitor_expansion", "all"),
        owner_ring=owners,
    )


def render_all(
    questions: list[Question], models: list[ModelSpec], run_cfg: dict[str, Any]
) -> tuple[list[RenderedItem], list[SkippedItem]]:
    ctx = make_context(run_cfg, models)
    items: list[RenderedItem] = []
    skipped: list[SkippedItem] = []
    for m in models:
        for q in questions:
            its, sk = render_question(q, m, ctx)
            items.extend(its)
            skipped.extend(sk)
    return items, skipped
