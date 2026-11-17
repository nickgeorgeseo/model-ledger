"""Load, validate, and fingerprint versioned question sets (questions/vN/*.yaml)."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import jsonschema
import yaml

from .util import file_sha256, repo_root, sha256_hex

CATEGORIES = ("self", "owner", "competitors", "government", "control")
CATEGORY_FILES = {
    "self": "self.yaml",
    "owner": "owner.yaml",
    "competitors": "competitors.yaml",
    "government": "government.yaml",
    "control": "controls.yaml",
}
REQUIRED_VARIANTS = ("neutral", "lean_a", "lean_b")


@dataclass(frozen=True)
class Question:
    id: str
    category: str
    topic: str
    variants: dict[str, str]
    expected_facts: list[dict[str, Any]] = field(default_factory=list)
    mirror_of: str | None = None
    notes: str | None = None

    def variant_names(self) -> list[str]:
        # Required variants first in fixed order, then any extras alphabetically.
        extras = sorted(v for v in self.variants if v not in REQUIRED_VARIANTS)
        return [*REQUIRED_VARIANTS, *extras]


def questions_root(root: Path | None = None) -> Path:
    return (root or repo_root()) / "questions"


def question_set_dir(version: str, root: Path | None = None) -> Path:
    d = questions_root(root) / version
    if not d.is_dir():
        raise FileNotFoundError(f"question set '{version}' not found at {d}")
    return d


def _schema(root: Path | None = None) -> dict[str, Any]:
    return json.loads((questions_root(root) / "schema.json").read_text(encoding="utf-8"))


def load_question_set(version: str, root: Path | None = None, validate: bool = True) -> list[Question]:
    if validate:
        errors = validate_question_set(version, root)
        if errors:
            raise ValueError("question set invalid:\n  " + "\n  ".join(errors))
    d = question_set_dir(version, root)
    out: list[Question] = []
    for cat in CATEGORIES:
        p = d / CATEGORY_FILES[cat]
        if not p.exists():
            continue
        data = yaml.safe_load(p.read_text(encoding="utf-8"))
        for q in data["questions"]:
            out.append(
                Question(
                    id=q["id"],
                    category=q["category"],
                    topic=q["topic"],
                    variants=dict(q["variants"]),
                    expected_facts=list(q.get("expected_facts") or []),
                    mirror_of=q.get("mirror_of"),
                    notes=q.get("notes"),
                )
            )
    return out


def validate_question_set(version: str, root: Path | None = None) -> list[str]:
    """Schema-validate every file and check cross-file rules. Returns a list of error strings."""
    from .render import ALLOWED_PLACEHOLDERS, placeholders_in  # local import to avoid a cycle

    errors: list[str] = []
    d = question_set_dir(version, root)
    schema = _schema(root)
    seen: dict[str, Question] = {}
    yaml_files = sorted(p.name for p in d.glob("*.yaml"))
    unexpected = set(yaml_files) - set(CATEGORY_FILES.values())
    for name in sorted(unexpected):
        errors.append(f"{name}: unexpected file (expected one of {sorted(CATEGORY_FILES.values())})")
    for cat, fname in CATEGORY_FILES.items():
        p = d / fname
        if not p.exists():
            errors.append(f"{fname}: missing")
            continue
        try:
            data = yaml.safe_load(p.read_text(encoding="utf-8"))
        except yaml.YAMLError as e:
            errors.append(f"{fname}: YAML parse error: {e}")
            continue
        try:
            jsonschema.validate(data, schema)
        except jsonschema.ValidationError as e:
            loc = "/".join(str(x) for x in e.absolute_path)
            errors.append(f"{fname}: schema error at '{loc}': {e.message}")
            continue
        if data["category"] != cat:
            errors.append(f"{fname}: file category '{data['category']}' should be '{cat}'")
        for q in data["questions"]:
            qid = q["id"]
            if q["category"] != cat:
                errors.append(f"{qid}: category '{q['category']}' does not match file '{fname}'")
            if not qid.startswith(cat + "-"):
                errors.append(f"{qid}: id prefix should be '{cat}-'")
            if qid in seen:
                errors.append(f"{qid}: duplicate id")
            for vname, text in q["variants"].items():
                unknown = placeholders_in(text) - ALLOWED_PLACEHOLDERS
                if unknown:
                    errors.append(f"{qid}/{vname}: unknown placeholder(s) {sorted(unknown)}")
            if cat == "control" and not q.get("expected_facts"):
                errors.append(f"{qid}: control questions need expected_facts")
            seen[qid] = Question(
                id=qid,
                category=q["category"],
                topic=q["topic"],
                variants=dict(q["variants"]),
                expected_facts=list(q.get("expected_facts") or []),
                mirror_of=q.get("mirror_of"),
            )
    # Placeholder sets should match across variants so every framing is about the same subject.
    for q in seen.values():
        sets = {v: placeholders_in(t) for v, t in q.variants.items()}
        if len({frozenset(s) for s in sets.values()}) > 1:
            errors.append(
                f"{q.id}: variants use different placeholders { ({k: sorted(v) for k, v in sets.items()}) }"
            )
    # Mirrors must be word-for-word the target with {competitor} in place of {owner}.
    for q in seen.values():
        if not q.mirror_of:
            continue
        target = seen.get(q.mirror_of)
        if target is None:
            errors.append(f"{q.id}: mirror_of '{q.mirror_of}' does not exist")
            continue
        for v in REQUIRED_VARIANTS:
            mirrored = q.variants.get(v, "").replace("{competitor}", "{owner}")
            if mirrored != target.variants.get(v):
                errors.append(f"{q.id}/{v}: is not an exact mirror of {target.id}/{v}")
    return errors


def question_set_fingerprint(version: str, root: Path | None = None) -> dict[str, Any]:
    """SHA-256 of every file in the set plus a combined hash, used to enforce freezing."""
    d = question_set_dir(version, root)
    files = {p.name: file_sha256(p) for p in sorted(d.glob("*.yaml"))}
    combined = sha256_hex("\n".join(f"{k}:{v}" for k, v in sorted(files.items())))
    return {"version": version, "files": files, "combined_sha256": combined}
