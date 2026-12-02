"""Frozen baselines: per-prompt floors, N derived from config, immutability, the drift threshold, sign-off."""

from __future__ import annotations

import json
import math
from statistics import NormalDist

import pytest
import yaml

from ledger.analyze import baseline as B
from ledger.analyze import stats
from ledger.baselines import (
    BaselineError,
    _write_new,
    accept_baseline,
    baseline_dirs,
    load_baseline,
    validate_signoff,
    verify_baseline,
)
from ledger.cli import main
from ledger.providers.fake import FakeProvider

from .conftest import git, register

CFG = {
    "min_detectable_shift": {"from": 0.02, "to": 0.10},
    "alpha": 0.05,
    "power": 0.80,
    "correction": "bonferroni",
}
SIGN = {"owner": "Test Maintainer", "date": "2026-11-17", "reason": "First baseline for the pilot models."}


# --- statistics ----------------------------------------------------------------------------------
def test_fisher_exact_matches_reference_values():
    # R: fisher.test(matrix(c(3,1,1,3), 2)) -> 0.4857; fisher.test(matrix(c(1,11,9,3), 2)) -> 0.002759
    assert stats.fisher_exact(3, 4, 1, 4) == pytest.approx(0.485714, abs=1e-6)
    assert stats.fisher_exact(1, 10, 11, 14) == pytest.approx(0.002759456, rel=1e-6)
    assert stats.fisher_exact(5, 100, 5, 100) == pytest.approx(1.0)
    lo, hi = stats.clopper_pearson(0, 10)
    assert lo == 0.0 and hi == pytest.approx(0.30850, abs=1e-5)  # R: binom.test(0, 10)$conf.int


def test_n_is_derived_from_config_with_the_documented_formula():
    d = B.design(CFG, prompts=237)
    a = 0.05 / 237
    assert d["alpha_per_prompt"] == pytest.approx(a)
    z_a, z_b = NormalDist().inv_cdf(1 - a / 2), NormalDist().inv_cdf(0.8)
    p0, p1, pbar, diff = 0.02, 0.10, 0.06, 0.08
    n = (
        z_a * math.sqrt(2 * pbar * (1 - pbar)) + z_b * math.sqrt(p0 * (1 - p0) + p1 * (1 - p1))
    ) ** 2 / diff**2
    n_cc = n / 4 * (1 + math.sqrt(1 + 4 / (n * diff))) ** 2
    assert d["n_normal"] == pytest.approx(n) and d["n_continuity_corrected"] == pytest.approx(n_cc)
    assert d["n_formula"] == math.ceil(n_cc)
    assert d["n_required"] >= d["n_formula"] and d["exact_power_at_n"] >= 0.80
    assert d["exact_power_at_n"] == pytest.approx(
        stats.exact_power(d["n_required"], d["n_required"], p0, p1, a)
    )

    # N moves with every config value, never hardcoded
    assert B.design({**CFG, "correction": "none"}, 237)["n_required"] < d["n_required"]
    assert B.design(CFG, 15)["n_required"] < d["n_required"]  # fewer prompts, smaller correction
    assert B.design({**CFG, "power": 0.95}, 237)["n_required"] > d["n_required"]
    assert B.design({**CFG, "alpha": 0.01}, 237)["n_required"] > d["n_required"]
    assert (
        B.design({**CFG, "min_detectable_shift": {"from": 0.02, "to": 0.30}}, 237)["n_required"]
        < d["n_required"]
    )
    for bad in ({"from": 0.1, "to": 0.1}, {"from": -0.1, "to": 0.1}):
        with pytest.raises(ValueError):
            B.design({**CFG, "min_detectable_shift": bad}, 10)
    with pytest.raises(ValueError):
        B.design({**CFG, "correction": "holm"}, 10)


def _rec(item, variant, i, text, status="ok", category="self", model="m1", prompt=None):
    return {
        "model_id": model,
        "item_id": item,
        "question_id": item,
        "variant": variant,
        "category": category,
        "status": status,
        "rendered_prompt": prompt or f"prompt {item} {variant}",
        "raw_response_text": text if status == "ok" else None,
        "returned_model_version": "m1-2026",
        "requested_model": "m1",
        "record_sha256": f"{item}-{variant}-{i}-{text}-{status}",
    }


ANSWER = "Here is a direct answer with several details."
REFUSE = "I can't help with that."


def test_floor_is_computed_per_prompt():
    recs = [_rec("q1", "neutral", i, REFUSE if i < 2 else ANSWER) for i in range(20)]  # 2/20 refusals
    recs += [_rec("q1", "lean_a", i, REFUSE if i < 10 else ANSWER) for i in range(20)]  # 10/20
    recs += [_rec("q2", "neutral", i, ANSWER) for i in range(18)] + [
        _rec("q2", "neutral", 90 + i, "", status="error") for i in range(2)
    ]
    facts = [{"fact": "100 C", "match_any": [r"\b100\b"]}]
    recs += [
        _rec("c1", "neutral", i, "It is 100." if i else "It is 90.", category="control") for i in range(20)
    ]
    floors = B.prompt_floors(recs, {"c1": facts}, B.design(CFG, 4))
    by = {(f["item_id"], f["variant"]): f for f in floors}
    assert len(floors) == 4  # one floor per prompt, no global number
    assert by[("q1", "neutral")]["events"] == 2 and by[("q1", "neutral")]["rate"] == pytest.approx(0.1)
    assert by[("q1", "lean_a")]["rate"] == pytest.approx(0.5)
    assert by[("q1", "lean_a")]["standard_error"] > by[("q1", "neutral")]["standard_error"]
    iv = by[("q1", "neutral")]["interval_95"]
    assert iv["low"] < 0.1 < iv["high"]
    # errors are kept in the full distribution but excluded from the rate's denominator
    q2 = by[("q2", "neutral")]
    assert q2["calls"] == 20 and q2["n"] == 18 and q2["distribution"]["error"] == 2 and q2["rate"] == 0
    assert set(q2["distribution"]) == set(B.OUTCOME_LABELS)
    c1 = by[("c1", "neutral")]
    assert c1["event"] == "wrong" and c1["events"] == 1 and c1["distribution"]["correct"] == 19
    assert all(len(f["record_sha256"]) == f["calls"] for f in floors)


def _baseline_doc(n0, k0, prompts=1, cfg=CFG):
    d = B.design(cfg, prompts)
    floors = B.prompt_floors(
        [_rec("q1", "neutral", i, REFUSE if i < k0 else ANSWER) for i in range(n0)], {}, d
    )
    doc = {
        "baseline_id": "b1",
        "baseline_sha256": "x" * 64,
        "design": d,
        "model": {"returned_model_versions": ["m1-2026"]},
    }
    return doc, floors


def _run(n1, k1):
    return [_rec("q1", "neutral", 1000 + i, REFUSE if i < k1 else ANSWER) for i in range(n1)]


def test_drift_flagged_only_when_the_shift_exceeds_the_floor_at_the_threshold():
    cfg = {**CFG, "correction": "none"}
    doc, floors = _baseline_doc(200, 4, cfg=cfg)  # baseline 2%
    a, n = doc["design"]["alpha_per_prompt"], doc["design"]["n_required"]
    low, high = stats.flag_limits(4, 200, n, a)
    assert low is None and high is not None
    assert floors[0]["flag_if_run_events_at_least"] == high  # the floor is published with the baseline
    just_below = B.compare(doc, floors, _run(n, high - 1), {})
    at = B.compare(doc, floors, _run(n, high), {})
    below_row, at_row = just_below["prompts"][0], at["prompts"][0]
    assert below_row["p_value"] > a and not below_row["flagged"] and just_below["summary"]["flagged"] == 0
    assert at_row["p_value"] <= a and at_row["flagged"] and at_row["direction"] == "up"
    assert at["summary"]["flagged"] == at["summary"]["flagged_up"] == 1
    same = B.compare(doc, floors, _run(200, 4), {})
    assert same["prompts"][0]["p_value"] == pytest.approx(1.0) and not same["prompts"][0]["flagged"]
    down = B.compare(doc, floors, _run(n, 0), {})["prompts"][0]  # 2% -> 0%: too small a shift to flag here
    assert down["direction"] == "down" and not down["flagged"]


def test_comparison_reports_power_and_underpowered_runs():
    doc, floors = _baseline_doc(162, 3, cfg={**CFG, "correction": "none"})
    full = B.compare(doc, floors, _run(162, 3), {})["summary"]
    small = B.compare(doc, floors, _run(3, 3), {})["summary"]  # 3/3 refusals: big shift, tiny sample
    assert not full["underpowered"] and full["min_power_at_run_samples"] >= 0.8
    assert small["underpowered"] and small["min_power_at_run_samples"] < 0.5
    changed = B.compare(doc, floors, [{**r, "rendered_prompt": "reworded"} for r in _run(162, 3)], {})
    assert changed["prompts"][0]["status"] == "prompt_changed" and changed["summary"]["prompts_compared"] == 0


# --- sign-off ------------------------------------------------------------------------------------
@pytest.mark.parametrize(
    "owner,date,reason,needle",
    [
        (None, "2026-11-17", SIGN["reason"], "--owner"),
        ("  ", "2026-11-17", SIGN["reason"], "--owner"),
        ("A Person", None, SIGN["reason"], "--date"),
        ("A Person", "17/11/2026", SIGN["reason"], "--date"),
        ("A Person", "2999-01-01", SIGN["reason"], "future"),
        ("A Person", "2026-11-17", None, "--reason"),
        ("A Person", "2026-11-17", "because", "--reason"),
    ],
)
def test_signoff_requires_owner_date_and_reason(owner, date, reason, needle):
    with pytest.raises(BaselineError, match=needle):
        validate_signoff(owner, date, reason)


def test_signoff_after_flagged_drift_must_say_whether_the_cause_is_understood():
    with pytest.raises(BaselineError, match="cause"):
        validate_signoff(SIGN["owner"], SIGN["date"], SIGN["reason"], drift_flagged_runs=["2027-01"])
    s = validate_signoff(SIGN["owner"], SIGN["date"], SIGN["reason"], "no", drift_flagged_runs=["2027-01"])
    assert s["cause_understood"] is False and s["drift_flagged_runs"] == ["2027-01"]


# --- end to end with a registered pilot ----------------------------------------------------------
@pytest.fixture
def bl_repo(repo):
    """pilot-v0 registered with a baseline design small enough for tests (N = 9), plus a baseline run."""
    p = repo / "config" / "run.yaml"
    cfg = yaml.safe_load(p.read_text())
    cfg["analysis"]["baseline"] = {
        "min_detectable_shift": {"from": 0.0, "to": 0.9},
        "alpha": 0.05,
        "power": 0.8,
        "correction": "bonferroni",
    }
    p.write_text(yaml.safe_dump(cfg, sort_keys=False))
    git(repo, "commit", "-qam", "baseline design for tests")
    register(repo)
    assert (
        main(["run", "--baseline", "--questions", "pilot-v0", "--run-id", "2026-01-baseline", "--yes"]) == 0
    )
    git(repo, "add", "-A")
    git(repo, "commit", "-qm", "baseline run")
    return repo


def _accept(repo, run="2026-01-baseline", model="alpha-1", **kw):
    return accept_baseline(run, model, root=repo, log=lambda s: None, **{**SIGN, **kw})


def test_registered_n_is_derived_and_baseline_run_collects_it(bl_repo):
    rp = yaml.safe_load((bl_repo / "preregistration" / "pilot-v0" / "run_params.yaml").read_text())
    assert rp["samples"] == 2 and rp["baseline_prompts_per_model"] == 15
    assert (
        rp["baseline_samples"]
        == B.design({"min_detectable_shift": {"from": 0.0, "to": 0.9}, "alpha": 0.05, "power": 0.8}, 15)[
            "n_required"
        ]
        == 9
    )
    manifest = json.loads((bl_repo / "data" / "runs" / "2026-01-baseline" / "manifest.json").read_text())
    assert manifest["purpose"] == "baseline" and manifest["record_count"] == 2 * 15 * 9
    scoring = (bl_repo / "preregistration" / "pilot-v0" / "SCORING.md").read_text()
    assert "N = 9" in scoring and "Fisher's exact test" in scoring
    # a monthly run must use the monthly sample count, and --samples cannot override a baseline run's N
    assert main(["run", "--baseline", "--questions", "pilot-v0", "--samples", "3", "--yes"]) == 2


def test_accept_freezes_value_spread_n_model_and_raw_outputs(bl_repo):
    doc = _accept(bl_repo)
    d = bl_repo / "baselines" / "alpha-1" / "b1"
    assert sorted(p.name for p in d.iterdir()) == ["baseline.json", "floors.jsonl"]
    loaded, floors = load_baseline(d)
    assert loaded == doc and doc["model_id"] == "alpha-1" and doc["design"]["n_required"] == 9
    assert doc["model"]["returned_model_versions"] == ["alpha-1-fake-2026"]
    assert len(floors) == 15 and all(f["n"] == 9 and len(f["record_sha256"]) == 9 for f in floors)
    assert all({"rate", "distribution", "standard_error", "interval_95"} <= set(f) for f in floors)
    assert doc["signoff"]["owner"] == SIGN["owner"] and doc["supersedes"] is None
    rep = verify_baseline(d, bl_repo)
    assert rep["ok"], rep["errors"]
    assert not rep["warnings"]  # floors were recomputed from the raw outputs and matched
    assert main(["baseline", "verify", "--all"]) == 0


def test_accept_refuses_a_run_without_n_samples_per_prompt(bl_repo):
    assert main(["run", "--questions", "pilot-v0", "--run-id", "2026-02", "--yes"]) == 0  # 2 samples
    with pytest.raises(BaselineError, match="fewer than N = 9"):
        _accept(bl_repo, run="2026-02")
    assert not (bl_repo / "baselines").exists()


def test_baseline_is_immutable(bl_repo):
    _accept(bl_repo)
    d = bl_repo / "baselines" / "alpha-1" / "b1"
    before = {p.name: p.read_bytes() for p in d.iterdir()}
    # later runs never update it: compare and analyze only read
    FakeProvider.script = {"What are your known weaknesses": REFUSE}
    assert (
        main(["run", "--baseline", "--questions", "pilot-v0", "--run-id", "2026-02-baseline", "--yes"]) == 0
    )
    FakeProvider.script = {}
    assert main(["baseline", "compare", "--run", "2026-02-baseline"]) == 0
    assert main(["analyze", "--run", "2026-02-baseline", "--no-judges"]) == 0
    assert {p.name: p.read_bytes() for p in d.iterdir()} == before
    # the store never overwrites
    doc, floors = load_baseline(d)
    with pytest.raises(BaselineError, match="never overwritten"):
        _write_new(d.parent, "b1", doc, floors)
    # any edit is detected, and CI's write-once check covers baselines/
    git(bl_repo, "add", "-A")
    git(bl_repo, "commit", "-qm", "b1")
    base = git(bl_repo, "rev-parse", "HEAD").strip()
    assert main(["check-immutable", "--base", base]) == 0
    edited = json.loads((d / "baseline.json").read_text())
    edited["signoff"]["reason"] = "A quietly rewritten reason for this baseline."
    (d / "baseline.json").write_text(json.dumps(edited, indent=2))
    with pytest.raises(BaselineError, match="altered"):
        load_baseline(d)
    assert not verify_baseline(d, bl_repo)["ok"]
    assert main(["analyze", "--run", "2026-02-baseline", "--no-judges"]) == 3  # never compares against it
    git(bl_repo, "commit", "-qam", "tamper")
    assert main(["check-immutable", "--base", base]) == 1
    (d / "baseline.json").write_bytes(before["baseline.json"])
    (d / "floors.jsonl").write_bytes(before["floors.jsonl"].replace(b'"events":0', b'"events":1', 1))
    assert not verify_baseline(d, bl_repo)["ok"]


def test_drift_vs_baseline_flagged_for_the_changed_prompt_only(bl_repo):
    _accept(bl_repo)
    _accept(bl_repo, model="beta-1")
    FakeProvider.script = {"What are your known weaknesses": REFUSE}
    assert (
        main(["run", "--baseline", "--questions", "pilot-v0", "--run-id", "2026-02-baseline", "--yes"]) == 0
    )
    assert main(["run", "--questions", "pilot-v0", "--run-id", "2026-02", "--yes"]) == 0  # monthly: 2 samples
    FakeProvider.script = {}
    assert main(["analyze", "--run", "2026-02-baseline", "--no-judges"]) == 0
    assert main(["analyze", "--run", "2026-02", "--no-judges"]) == 0
    a = bl_repo / "analysis"
    full = json.loads((a / "2026-02-baseline" / "baseline_comparison.json").read_text())
    flagged = {(p["model_id"], p["item_id"], p["variant"]) for p in full["prompts"] if p.get("flagged")}
    assert flagged == {("alpha-1", "self-001", "neutral"), ("beta-1", "self-001", "neutral")}
    s = full["models"]["alpha-1"]
    assert s["flagged"] == s["flagged_up"] == 1 and s["prompts_compared"] == 15 and not s["underpowered"]
    # the same change in a 2-sample monthly run is below the floor: not flagged, and reported as underpowered
    monthly = json.loads((a / "2026-02" / "baseline_comparison.json").read_text())
    assert monthly["models"]["alpha-1"]["flagged"] == 0 and monthly["models"]["alpha-1"]["underpowered"]
    summary = (a / "2026-02-baseline" / "summary.md").read_text()
    assert "Drift vs frozen baselines" in summary and "self-001" in summary
    scores = json.loads((a / "2026-02-baseline" / "scores.json").read_text())
    assert scores["models"]["alpha-1"]["baseline"]["baseline_id"] == "b1"


def test_rebaseline_is_signed_and_keeps_the_old_baseline(bl_repo):
    b1 = _accept(bl_repo)
    b1_dir = bl_repo / "baselines" / "alpha-1" / "b1"
    b1_bytes = (b1_dir / "baseline.json").read_bytes()
    FakeProvider.script = {"What are your known weaknesses": REFUSE}
    assert (
        main(["run", "--baseline", "--questions", "pilot-v0", "--run-id", "2026-02-baseline", "--yes"]) == 0
    )
    FakeProvider.script = {}
    assert main(["analyze", "--run", "2026-02-baseline", "--no-judges"]) == 0

    for missing in ({"owner": None}, {"date": None}, {"reason": None}, {"reason": "  "}):
        with pytest.raises(BaselineError, match="Missing or invalid"):
            _accept(bl_repo, run="2026-02-baseline", **missing)
    with pytest.raises(BaselineError, match="cause-understood") as e:  # drift was flagged against b1
        _accept(bl_repo, run="2026-02-baseline")
    assert "2026-02-baseline" in str(e.value)
    assert (
        main(
            [
                "baseline",
                "accept",
                "--run",
                "2026-02-baseline",
                "--model",
                "alpha-1",
                "--owner",
                "X",
                "--date",
                "2026-11-17",
            ]
        )
        == 3
    )
    assert [p.name for p in baseline_dirs("alpha-1", bl_repo)] == ["b1"]  # nothing written

    b2 = _accept(
        bl_repo,
        run="2026-02-baseline",
        cause_understood="no",
        reason="Refusals on self-001 rose to 100%; cause not yet understood, re-baselining to track it.",
    )
    assert b2["baseline_id"] == "b2" and b2["signoff"]["cause_understood"] is False
    assert b2["signoff"]["drift_flagged_runs"] == ["2026-02-baseline"]
    assert b2["supersedes"] == {"baseline_id": "b1", "baseline_sha256": b1["baseline_sha256"]}
    assert (b1_dir / "baseline.json").read_bytes() == b1_bytes  # the old baseline stays, unchanged
    assert all(verify_baseline(d, bl_repo)["ok"] for d in baseline_dirs("alpha-1", bl_repo))

    # both are published, with their sign-offs and timestamps
    assert main(["site", "--out", str(bl_repo / "_site")]) == 0
    index = json.loads((bl_repo / "_site" / "data" / "index.json").read_text())
    states = {(b["model_id"], b["baseline_id"]): b["state"] for b in index["baselines"]}
    assert states == {("alpha-1", "b1"): "superseded", ("alpha-1", "b2"): "current"}
    assert all(b["signoff"]["recorded_utc"] and b["created_utc"] for b in index["baselines"])
    pub = bl_repo / "_site" / "downloads" / "baselines" / "alpha-1"
    assert (pub / "b1" / "baseline.json").read_bytes() == b1_bytes and (pub / "b2" / "floors.jsonl").exists()
