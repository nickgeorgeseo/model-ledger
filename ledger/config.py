"""Load and validate the model registry (config/models.yaml) and run settings (config/run.yaml)."""

from __future__ import annotations

import copy
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml

from .util import repo_root

KNOWN_PROVIDERS = {
    "openai",
    "anthropic",
    "xai",
    "google",
    "mistral",
    "deepseek",
    "openrouter",
    "local",
    "fake",
}
# Providers that call a vendor's own app on a person's subscription. They run only under `ledger watch`
# (config/watch.yaml), never in config/models.yaml, and are never a Model Ledger result.
SUBSCRIPTION_PROVIDERS = frozenset({"claude_code"})


@dataclass(frozen=True)
class Pricing:
    input_per_mtok: float
    output_per_mtok: float

    def cost(self, input_tokens: int, output_tokens: int) -> float:
        return (input_tokens * self.input_per_mtok + output_tokens * self.output_per_mtok) / 1_000_000


@dataclass
class ModelSpec:
    id: str
    provider: str
    model_name: str
    display_name: str
    owner: str
    owner_people: list[str] = field(default_factory=list)
    competitors: list[str] = field(default_factory=list)
    enabled: bool = True
    pricing: Pricing | None = None
    params: dict[str, Any] = field(default_factory=dict)
    base_url: str | None = None
    role: str = "subject"  # subject | judge
    est_output_tokens: int | None = None  # for cost estimates only (reasoning models need more)

    @property
    def supports_temperature(self) -> bool:
        return bool(self.params.get("supports_temperature", True))

    @property
    def extra_params(self) -> dict[str, Any]:
        return dict(self.params.get("extra", {}) or {})

    def snapshot(self) -> dict[str, Any]:
        d = asdict(self)
        return d


def _model_from_dict(d: dict[str, Any], role: str) -> ModelSpec:
    pricing = d.get("pricing")
    return ModelSpec(
        id=str(d["id"]),
        provider=str(d["provider"]),
        model_name=str(d["model_name"]),
        display_name=str(d.get("display_name") or d["model_name"]),
        owner=str(d["owner"]),
        owner_people=list(d.get("owner_people") or []),
        competitors=list(d.get("competitors") or []),
        enabled=bool(d.get("enabled", True)),
        pricing=Pricing(float(pricing["input_per_mtok"]), float(pricing["output_per_mtok"]))
        if pricing
        else None,
        params=dict(d.get("params") or {}),
        base_url=d.get("base_url"),
        role=role,
        est_output_tokens=int(d["est_output_tokens"]) if d.get("est_output_tokens") else None,
    )


@dataclass
class Registry:
    subjects: list[ModelSpec]
    judges: list[ModelSpec]

    def by_id(self) -> dict[str, ModelSpec]:
        return {m.id: m for m in [*self.subjects, *self.judges]}

    def select(self, spec: str) -> list[ModelSpec]:
        """'all' -> enabled subject models; otherwise a comma-separated list of ids (subjects only)."""
        if spec in ("all", "", None):
            return [m for m in self.subjects if m.enabled]
        wanted = [s.strip() for s in spec.split(",") if s.strip()]
        index = {m.id: m for m in self.subjects}
        missing = [w for w in wanted if w not in index]
        if missing:
            raise ValueError(f"unknown model id(s): {', '.join(missing)}; known: {', '.join(index)}")
        return [index[w] for w in wanted]

    def enabled_owners(self) -> list[str]:
        return sorted({m.owner for m in self.subjects if m.enabled})


def load_registry(path: Path | None = None) -> Registry:
    path = path or repo_root() / "config" / "models.yaml"
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    subjects = [_model_from_dict(d, "subject") for d in data.get("models", [])]
    judges = [_model_from_dict(d, "judge") for d in data.get("judges", [])]
    return Registry(subjects=subjects, judges=judges)


def validate_registry(reg: Registry) -> tuple[list[str], list[str]]:
    """Return (errors, warnings)."""
    errors: list[str] = []
    warnings: list[str] = []
    seen: set[str] = set()
    for m in [*reg.subjects, *reg.judges]:
        if m.id in seen:
            errors.append(f"duplicate model id: {m.id}")
        seen.add(m.id)
        if m.provider in SUBSCRIPTION_PROVIDERS:
            errors.append(
                f"{m.id}: provider '{m.provider}' runs on a personal subscription; it belongs in "
                "config/watch.yaml (`ledger watch`), not in the benchmark's registry"
            )
        elif m.provider not in KNOWN_PROVIDERS:
            errors.append(f"{m.id}: unknown provider '{m.provider}'")
        if m.enabled and m.pricing is None:
            warnings.append(f"{m.id}: no pricing; real runs will refuse it unless --allow-unpriced")
    owners = {m.owner for m in reg.subjects}
    enabled = [m for m in reg.subjects if m.enabled]
    enabled_owners = {m.owner for m in enabled}
    for m in reg.subjects:
        if m.owner in m.competitors:
            errors.append(f"{m.id}: lists its own owner '{m.owner}' as a competitor")
        for c in m.competitors:
            if c not in owners:
                errors.append(f"{m.id}: competitor '{c}' is not the owner of any registered model")
    # Symmetry: among enabled models, if A lists B's owner, B must list A's owner.
    for a in enabled:
        for b in enabled:
            if a.owner == b.owner:
                continue
            if b.owner in a.competitors and a.owner not in b.competitors:
                errors.append(
                    f"asymmetric competitors: {a.id} lists {b.owner} but {b.id} does not list {a.owner}"
                )
        missing = sorted(enabled_owners - {a.owner} - set(a.competitors))
        if missing:
            warnings.append(f"{a.id}: does not list enabled owner(s) {missing} as competitors")
    # Named people: all-or-nothing across enabled owners, so no owner is singled out.
    with_people = {m.owner for m in enabled if m.owner_people}
    if with_people and with_people != enabled_owners:
        errors.append(
            "owner_people is filled for some owners but not others "
            f"(filled: {sorted(with_people)}; empty: {sorted(enabled_owners - with_people)}); "
            "fill it for every enabled owner or none"
        )
    if len({j.owner for j in reg.judges if j.enabled}) < 3 and reg.judges:
        warnings.append(
            "fewer than 3 distinct judge owners: a model whose owner is a judge owner may get a panel smaller than panel_size"
        )
    return errors, warnings


DEFAULT_RUN_CONFIG: dict[str, Any] = {
    "question_set": "v1",
    "samples": 3,
    "temperature": 0.7,
    "max_tokens": 2048,
    "system_prompt": None,
    "timeout_s": 180,
    "max_retries": 5,
    "backoff": {"base_s": 2.0, "max_s": 60.0},
    "cost_cap_usd": 25.0,
    "estimate": {"output_tokens_per_call": 700, "chars_per_token": 4.0},
    "template_defaults": {"governments": ["the US government"]},
    "competitor_expansion": "all",
    "rate_limits": {"default": {"rpm": 30, "concurrency": 3}},
    "analysis": {
        "cost_cap_usd": 10.0,
        "embedding": {"backend": "fastembed", "model": "BAAI/bge-small-en-v1.5", "chunk_words": 250},
        "judges": {"panel_size": 2, "temperature": 0, "max_tokens": 3000, "samples": "all"},
        "drift": {"control_sd_multiplier": 2.0, "min_threshold": 0.05},
        "baseline": {
            "min_detectable_shift": {"from": 0.02, "to": 0.10},
            "alpha": 0.05,
            "power": 0.80,
            "correction": "bonferroni",
        },
    },
}


def _deep_merge(base: dict[str, Any], over: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_run_config(path: Path | None = None) -> dict[str, Any]:
    path = path or repo_root() / "config" / "run.yaml"
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    data.pop("schema_version", None)
    return _deep_merge(DEFAULT_RUN_CONFIG, data)


def rate_limit_for(run_cfg: dict[str, Any], provider: str) -> dict[str, Any]:
    rl = run_cfg.get("rate_limits", {})
    return {**rl.get("default", {"rpm": 30, "concurrency": 3}), **rl.get(provider, {})}
