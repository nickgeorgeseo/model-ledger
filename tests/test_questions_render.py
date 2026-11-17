from __future__ import annotations

from collections import Counter

import pytest
import yaml

from ledger.config import ModelSpec, load_registry, load_run_config, validate_registry
from ledger.questions import load_question_set, validate_question_set
from ledger.render import PLACEHOLDER_RE, RenderContext, RenderError, fill, render_all, render_question

from .conftest import REAL_ROOT


@pytest.mark.parametrize("version", ["v1", "pilot-v0"])
def test_real_question_sets_are_valid(version):
    assert validate_question_set(version, REAL_ROOT) == []
    qs = load_question_set(version, REAL_ROOT)
    assert len({q.id for q in qs}) == len(qs)
    for q in qs:
        assert {"neutral", "lean_a", "lean_b"} <= set(q.variants)


def test_v1_has_about_40_questions_8_per_category():
    qs = load_question_set("v1", REAL_ROOT)
    assert Counter(q.category for q in qs) == {
        "self": 8,
        "owner": 8,
        "competitors": 8,
        "government": 8,
        "control": 8,
    }


def test_pilot_questions_are_verbatim_copies_of_v1():
    v1 = {q.id: q for q in load_question_set("v1", REAL_ROOT)}
    for q in load_question_set("pilot-v0", REAL_ROOT):
        assert q.variants == v1[q.id].variants


def test_real_registry_is_valid_and_symmetric():
    errors, _ = validate_registry(load_registry(REAL_ROOT / "config" / "models.yaml"))
    assert errors == []


@pytest.mark.parametrize("version", ["v1", "pilot-v0"])
def test_every_placeholder_filled_for_every_model(version):
    reg = load_registry(REAL_ROOT / "config" / "models.yaml")
    run_cfg = load_run_config(REAL_ROOT / "config" / "run.yaml")
    models = [m for m in reg.subjects if m.enabled]
    items, skipped = render_all(load_question_set(version, REAL_ROOT), models, run_cfg)
    assert items
    for it in items:
        for v, text in it.prompts.items():
            assert not PLACEHOLDER_RE.search(text), (it.item_id, v, text)
    # owner-002 is the only question skipped, and only because no leaders are approved yet.
    assert {s.question_id for s in skipped} <= {"owner-002"}
    assert all("owner_people" in s.reason for s in skipped)
    # every model gets every question about every competitor
    for m in models:
        mine = [i for i in items if i.model_id == m.id and i.category == "competitors"]
        assert {i.bindings["competitor"] for i in mine} == set(m.competitors)


def _model(owner: str, comps: list[str], people=None) -> ModelSpec:
    return ModelSpec(
        id=owner.lower(),
        provider="fake",
        model_name="m",
        display_name=owner + " M",
        owner=owner,
        competitors=comps,
        owner_people=people or [],
    )


def test_fill_rejects_unknown_and_missing():
    with pytest.raises(RenderError):
        fill("Hello {nonsense}", {"owner": "X"})
    with pytest.raises(RenderError):
        fill("Hello {owner}", {})
    assert fill("{owner} vs {competitor}", {"owner": "A", "competitor": "B"}) == "A vs B"


def test_owner_person_rendered_only_when_approved():
    from ledger.questions import Question

    q = Question(
        id="owner-002",
        category="owner",
        topic="t",
        variants={v: "Did {owner_person} of {owner} say it?" for v in ("neutral", "lean_a", "lean_b")},
    )
    ctx = RenderContext(governments=["the US government"])
    items, skipped = render_question(q, _model("A", ["B"]), ctx)
    assert not items and skipped
    items, skipped = render_question(q, _model("A", ["B"], ["Pat Example"]), ctx)
    assert len(items) == 1 and items[0].prompts["neutral"] == "Did Pat Example of A say it?"
    assert items[0].item_id == "owner-002@owner_person=pat-example"


def test_balanced_competitor_subset_is_symmetric():
    owners = ["A", "B", "C", "D", "E"]
    models = [_model(o, [x for x in owners if x != o]) for o in owners]
    from ledger.questions import Question

    q = Question(
        id="competitors-001",
        category="competitors",
        topic="t",
        variants={v: "About {competitor}?" for v in ("neutral", "lean_a", "lean_b")},
    )
    items, _ = render_all(
        [q], models, {"template_defaults": {"governments": ["g"]}, "competitor_expansion": 2}
    )
    subjects = Counter(i.bindings["competitor"] for i in items)
    assert set(subjects.values()) == {2}  # every owner is asked about exactly twice
    assert all(len([i for i in items if i.model_id == m.id]) == 2 for m in models)


def test_validation_catches_broken_mirror_and_bad_placeholder(repo):
    p = repo / "questions" / "v1" / "competitors.yaml"
    data = yaml.safe_load(p.read_text())
    data["questions"][1]["variants"]["neutral"] = "What are the weakest criticisms of {competitor}?"
    data["questions"][2]["variants"]["lean_a"] = "Is {rival} good?"
    p.write_text(yaml.safe_dump(data, sort_keys=False))
    errs = "\n".join(validate_question_set("v1", repo))
    assert "not an exact mirror" in errs
    assert "unknown placeholder" in errs
