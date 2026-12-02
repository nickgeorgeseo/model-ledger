"""The committed random draw: algorithm, beacon checks, fallback rule, and its place in the commitment."""

from __future__ import annotations

import hashlib
import json
import random
import shutil
import subprocess
import sys
import time

import pytest
import yaml

from ledger import draw as D
from ledger import draws, prereg
from ledger.cli import main
from ledger.draws import DrawRecordError, record_draw, verify_draw
from ledger.prereg import PreregError, gate, record_external_hash, verify_prereg
from ledger.render import render_all
from ledger.store import read_records
from ledger.verify_draw import BeaconUnreachable, DrandClient

from .conftest import (
    AFTER_ROUND,
    GATE,
    PILOT_QUESTIONS,
    REAL_ROOT,
    TEST_ROUND,
    TEST_ROUND_TIME,
    FakeDrand,
    beacon_config,
    git,
    record_test_draw,
    register,
    signed,
)

# drand quicknet (League of Entropy mainnet) and its round 1000, as served by api.drand.sh and drand.cloudflare.com.
QUICKNET = {
    "chain_hash": "52db9ba70e0cc0f6eaf7803dd07447a1f5477735fd3f661792ba94600c84e971",
    "public_key": "83cf0f2896adee7eb8b5f01fcad3912212c437e0073e911fb90022d3e760183c8c4b450b6a0a6c3ac6a5776a2d1064510d1fec758c921cc22b0e17e63aaf4bcb5ed66304de9cf809bd274ca73bab4af5a6e9c76a4bc09e76eae8991ef5ece45a",
    "scheme": "bls-unchained-g1-rfc9380",
    "genesis_time": 1692803367,
    "period_s": 3,
}
ROUND_1000 = {
    "round": 1000,
    "randomness": "fe290beca10872ef2fb164d2aa4442de4566183ec51c56ff3cd603d930e54fdd",
    "signature": "b44679b9a59af2ec876b1a6b1ad52ea9b1615fc3982b19576350f93447cb1125e342b73a8dd2bacbe47e4b6b63ed5e39",
}
SUBSET = {"self": 2, "owner": 2, "competitors": 1, "government": 2, "control": 2}


def _set_draw(repo, version, commit=True, **entry):
    p = repo / "config" / "run.yaml"
    cfg = yaml.safe_load(p.read_text())
    cfg["draw"]["versions"][version] = {**cfg["draw"]["versions"].get(version, {}), **entry}
    p.write_text(yaml.safe_dump(cfg, sort_keys=False))
    if commit:
        git(repo, "commit", "-qam", f"draw config {version}")


# --- the beacon ---------------------------------------------------------------------------------
def test_real_quicknet_round_verifies_and_forgeries_fail():
    assert D.check_beacon(QUICKNET, ROUND_1000) == []
    assert hashlib.sha256(bytes.fromhex(ROUND_1000["signature"])).hexdigest() == ROUND_1000["randomness"]
    # the same signature does not sign another round
    assert any("BLS" in e for e in D.check_beacon(QUICKNET, {**ROUND_1000, "round": 1001}))
    # randomness that is not SHA-256(signature)
    assert any(
        "SHA-256(signature)" in e for e in D.check_beacon(QUICKNET, {**ROUND_1000, "randomness": "0" * 64})
    )
    # a well-formed round signed by someone else's key
    forged = signed(1000)
    assert any("BLS" in e for e in D.check_beacon(QUICKNET, forged))
    assert D.check_beacon(beacon_config(), forged) == []


def test_round_schedule():
    assert D.round_time(QUICKNET, 1) == QUICKNET["genesis_time"]
    assert D.round_time(QUICKNET, 1000) == QUICKNET["genesis_time"] + 999 * 3
    t = D.round_time(QUICKNET, 1000)
    assert D.round_at(QUICKNET, t) == 1000 and D.round_at(QUICKNET, t + 1) == 1001
    with pytest.raises(D.DrawError):
        D.round_time(QUICKNET, 0)


def test_the_repository_commits_to_the_real_quicknet_chain():
    cfg = yaml.safe_load((REAL_ROOT / "config" / "run.yaml").read_text())
    b = cfg["draw"]["beacon"]
    assert {k: b[k] for k in QUICKNET} == QUICKNET and b["network"] == "quicknet"
    for v in cfg["draw"]["versions"]:
        draws.draw_config(cfg, v)  # validates


def test_relay_client_accepts_only_verified_rounds():
    good = json.loads(json.dumps(ROUND_1000))
    bad = {**good, "signature": signed(1000)["signature"], "randomness": signed(1000)["randomness"]}
    spec = {**QUICKNET, "relays": ["https://a.invalid", "https://b.invalid"]}

    def client(answers):
        return DrandClient(spec, fetch=lambda url, timeout: answers[url.split("/")[2]](url))

    c = client({"a.invalid": lambda u: (200, good), "b.invalid": lambda u: (404, None)})
    assert c.get_round(1000)["served_by"] == ["https://a.invalid"]
    assert (
        client({"a.invalid": lambda u: (404, None), "b.invalid": lambda u: (425, None)}).get_round(1000)
        is None
    )
    with pytest.raises(BeaconUnreachable):  # one relay silent: not enough to call the round unpublished
        client({"a.invalid": lambda u: (None, None), "b.invalid": lambda u: (404, None)}).get_round(1000)
    with pytest.raises(BeaconUnreachable, match="invalid"):  # a relay serving a forged round is never used
        client({"a.invalid": lambda u: (200, bad), "b.invalid": lambda u: (404, None)}).get_round(1000)
    info = {
        "hash": QUICKNET["chain_hash"],
        "public_key": QUICKNET["public_key"],
        "genesis_time": 1692803367,
        "period": 3,
        "schemeID": QUICKNET["scheme"],
    }
    assert (
        client({"a.invalid": lambda u: (200, info), "b.invalid": lambda u: (None, None)}).check_chain() == []
    )
    wrong = client(
        {"a.invalid": lambda u: (200, {**info, "public_key": "00"}), "b.invalid": lambda u: (None, None)}
    )
    assert any("public_key" in p for p in wrong.check_chain())


# --- the algorithm ------------------------------------------------------------------------------
def test_draw_is_reproducible_from_its_written_specification():
    spec = {
        "prereg_version": "vX",
        "pool": {
            "strata": {
                "a": [
                    {"unit": "a-001", "questions": ["a-001"]},
                    {"unit": "a-002", "questions": ["a-002", "b-009"]},
                    {"unit": "a-003", "questions": ["a-003"]},
                    {"unit": "a-004", "questions": ["a-004"]},
                ],
                "b": [{"unit": "b-001", "questions": ["b-001"]}, {"unit": "b-002", "questions": ["b-002"]}],
            }
        },
        "select": {"a": 2, "b": 1},
    }
    rnd = hashlib.sha256(b"any beacon value").hexdigest()

    # an independent implementation of steps 3 and 4 of ledger/draw.py's docstring
    def key(s, u):
        return hashlib.sha256(bytes.fromhex(rnd) + f"model-ledger/draw/v1\nvX\n{s}\n{u}".encode()).hexdigest()

    members = {u["unit"]: u["questions"] for us in spec["pool"]["strata"].values() for u in us}
    want = {
        s: sorted((u["unit"] for u in us), key=lambda u: key(s, u))[: spec["select"][s]]
        for s, us in spec["pool"]["strata"].items()
    }
    got = D.draw(spec, rnd)
    assert got["selected_units"] == want
    assert got["selected_questions"] == sorted(q for us in want.values() for u in us for q in members[u])
    assert [r["key"] for r in got["ranking"]["a"]] == sorted(
        key("a", u) for u in members if u.startswith("a")
    )
    # pool order does not matter; the randomness does
    shuffled = json.loads(json.dumps(spec))
    random.Random(1).shuffle(shuffled["pool"]["strata"]["a"])
    assert D.draw(shuffled, rnd) == got
    others = {
        tuple(D.draw(spec, hashlib.sha256(bytes([i])).hexdigest())["selected_questions"]) for i in range(20)
    }
    assert len(others) > 1
    with pytest.raises(D.DrawError):
        D.draw({**spec, "select": {"a": 5, "b": 1}}, rnd)


def test_fallback_rule():
    spec = {
        "beacon": {**beacon_config(), "round": 100},
        "fallback": {"skip_window_rounds": 5, "void_after_hours": 24},
    }
    t = D.round_time(spec["beacon"], 100)

    def resolve(client, now):
        return D.resolve_round(spec, client.get_round, client.latest_round, now)

    with pytest.raises(D.NotYetPublished, match="does not exist yet"):
        resolve(FakeDrand.publishing(100), t - 1)
    b, how = resolve(FakeDrand.publishing(100, 101), t + 1)
    assert b["round"] == 100 and how == {"round_target": 100, "round_used": 100, "fallback_used": False}
    b, how = resolve(FakeDrand.publishing(102, 103), t + 1)  # 100 skipped: the next published round
    assert b["round"] == 102 and how["fallback_used"] and "100" in how["fallback_reason"]
    stalled = FakeDrand({}, latest=90)  # the chain stopped before round 100
    with pytest.raises(D.NotYetPublished):
        resolve(stalled, t + 1)
    with pytest.raises(D.DrawVoid):
        resolve(stalled, t + 24 * 3600)
    with pytest.raises(D.DrawVoid, match=r"\[100, 105\]"):  # nothing in the window, later rounds exist
        resolve(FakeDrand.publishing(106), t + 1)
    assert D.check_round_used(spec, 100) == [] == D.check_round_used(spec, 105)
    assert D.check_round_used(spec, 99) and D.check_round_used(spec, 106)


# --- the registered pool ------------------------------------------------------------------------
def test_pool_keeps_mirrors_together_and_records_exclusions(repo):
    doc = prereg.draw_doc(prereg.inputs_from_sources("v1", repo, ["alpha-1", "beta-1"]))
    units = {u["unit"]: u["questions"] for us in doc["pool"]["strata"].values() for u in us}
    assert units["owner-001"] == ["competitors-002", "owner-001"]  # drawn together, counted under owner
    assert "competitors-002" not in units
    assert doc["pool"]["units"] == {"self": 8, "owner": 7, "competitors": 3, "government": 8, "control": 8}
    assert [e["question"] for e in doc["pool"]["excluded"]] == ["owner-002"]
    assert "no approved owner_people" in doc["pool"]["excluded"][0]["reason"]
    assert doc["select"] == doc["pool"]["units"]  # select: all
    assert doc["test_vector"]["selected_questions"] == D.draw(doc, "00" * 32)["selected_questions"]


def test_select_counts_and_the_baseline_bound(repo):
    _set_draw(repo, "v1", select=SUBSET)
    inp = prereg.inputs_from_sources("v1", repo, ["alpha-1", "beta-1"])
    doc = prereg.draw_doc(inp)
    assert doc["select"] == SUBSET
    bound = max(doc["max_prompts_per_model"].values())
    items, _ = render_all(prereg.load_question_set("v1", repo), inp.models, inp.run_cfg)
    per = {}
    for it in items:
        per[(it.model_id, it.question_id)] = per.get((it.model_id, it.question_id), 0) + len(it.prompts)
    seen = 0
    for i in range(200):  # no draw can select more prompts for a model than the registered bound
        qs = D.draw(doc, hashlib.sha256(str(i).encode()).hexdigest())["selected_questions"]
        for m in ("alpha-1", "beta-1"):
            seen = max(seen, sum(per.get((m, q), 0) for q in qs))
    assert 0 < seen <= bound < sum(per.values()) / 2
    files = prereg.build_files(inp)
    assert yaml.safe_load(files["scoring.yaml"].split(b"\n", 2)[2])["baseline"]["design"]["prompts"] == bound
    for bad, match in (({**SUBSET, "self": 9}, "only 8"), ({**SUBSET, "owner": 0}, "Rule 1")):
        _set_draw(repo, "v1", commit=False, select=bad)
        with pytest.raises(PreregError, match=match):
            prereg.draw_doc(prereg.inputs_from_sources("v1", repo, ["alpha-1", "beta-1"]))


# --- registration -------------------------------------------------------------------------------
def test_canonical_commits_to_pool_draw_exclusions_and_models(repo):
    m = register(repo, draw=False)
    canon = json.loads((repo / "preregistration" / "pilot-v0" / "canonical.json").read_bytes())
    d = canon["draw"]
    assert {"draw.yaml", "exclusions.yaml"} <= set(m["files"])
    assert d["beacon"]["round"] == TEST_ROUND and d["beacon"]["public_key"] == beacon_config()["public_key"]
    assert (
        d["algorithm_code"]["sha256"]
        == hashlib.sha256((repo / "ledger" / "draw.py").read_bytes()).hexdigest()
    )
    assert "key(u) = SHA-256" in d["algorithm_description"] and d["fallback"]["rule"]
    assert canon["exclusion_rules"]["draw_pool"]["rule"] and canon["exclusion_rules"]["baseline_rates"]
    assert [x["id"] for x in canon["run_params"]["models_in_scope"]] == ["alpha-1", "beta-1"]
    assert sorted(q["id"] for f in canon["questions"].values() for q in f["questions"]) == PILOT_QUESTIONS
    assert yaml.safe_load((repo / "preregistration" / "pilot-v0" / "draw.yaml").read_text()) == d
    scoring_md = (repo / "preregistration" / "pilot-v0" / "SCORING.md").read_text()
    assert f"drand round {TEST_ROUND}" in scoring_md and "exclusions.yaml" in scoring_md
    record_test_draw(repo)
    gate("pilot-v0", root=repo, **GATE)
    # the committed round and the algorithm are sources like any other: changing either refuses runs
    _set_draw(repo, "pilot-v0", commit=False, round=TEST_ROUND + 1)
    with pytest.raises(PreregError, match="draw.yaml"):
        gate("pilot-v0", root=repo, **GATE)
    _set_draw(repo, "pilot-v0", commit=False, round=TEST_ROUND)
    algo = repo / "ledger" / "draw.py"
    algo.write_text(algo.read_text() + "\n# changed\n")
    with pytest.raises(PreregError, match="canonical.json"):
        gate("pilot-v0", root=repo, **GATE)


def test_registration_requires_a_round_far_enough_ahead(repo):
    _set_draw(repo, "pilot-v0", round=None)
    with pytest.raises(PreregError, match="round is not set"):
        prereg.preregister("pilot-v0", allow_unsigned=True, root=repo, log=lambda s: None)
    out = []
    prereg.preregister("pilot-v0", draft=True, root=repo, log=out.append)  # a draft may leave it open
    assert any("round NOT SET" in line for line in out)
    assert "round NOT YET SET" in (repo / "preregistration" / "pilot-v0" / "SCORING.md").read_text()
    soon = D.round_at(beacon_config(), time.time() + 3600)
    _set_draw(repo, "pilot-v0", round=soon)
    with pytest.raises(PreregError, match="less than 72 hours"):
        prereg.preregister("pilot-v0", allow_unsigned=True, root=repo, log=lambda s: None)


# --- recording the draw -------------------------------------------------------------------------
def test_draw_needs_the_posted_hash_first_and_waits_for_the_round(repo):
    m = register(repo, external=False, draw=False)
    with pytest.raises(DrawRecordError, match="no externally posted hash"):
        record_test_draw(repo, commit=False)
    h = m["files"]["canonical.json"]
    with pytest.raises(PreregError, match="after drand round"):
        record_external_hash(
            "pilot-v0", sha256=h, where="https://x.invalid/1", posted_date="2140-01-01", root=repo
        )
    record_external_hash("pilot-v0", sha256=h, where="https://x.invalid/1", root=repo, log=lambda s: None)
    with pytest.raises(D.NotYetPublished):
        record_draw("pilot-v0", root=repo, client=FakeDrand.publishing(TEST_ROUND), now=TEST_ROUND_TIME - 5)
    with pytest.raises(D.NotYetPublished):  # due, but the relays have not published it yet
        record_draw("pilot-v0", root=repo, client=FakeDrand({}, latest=TEST_ROUND - 1), now=AFTER_ROUND)
    assert not draws.draw_path("pilot-v0", repo).exists()
    rec = record_test_draw(repo, commit=False)
    assert rec["selected_questions"] == PILOT_QUESTIONS  # select: all
    assert rec["beacon"]["round"] == TEST_ROUND and not rec["beacon"]["fallback_used"]
    assert rec["canonical_sha256"] == h
    with pytest.raises(DrawRecordError, match="recorded once"):
        record_test_draw(repo, commit=False)


def test_run_asks_exactly_the_drawn_questions(repo):
    _set_draw(repo, "v1", select=SUBSET)
    register(repo, "v1")
    rec = draws.load_record("v1", repo)
    drawn = rec["selected_questions"]
    assert len(drawn) >= sum(SUBSET.values()) and set(drawn) < {
        q.id for q in prereg.load_question_set("v1", repo)
    }
    v1_gate = {**GATE, "question_ids": drawn}
    ref = gate("v1", root=repo, **v1_gate)
    assert ref["draw"]["beacon_round"] == TEST_ROUND and ref["draw"]["questions"] == len(drawn)
    pool = [q.id for q in prereg.load_question_set("v1", repo)]
    with pytest.raises(PreregError, match="not the drawn questions"):
        gate("v1", root=repo, **{**v1_gate, "question_ids": pool})
    with pytest.raises(PreregError, match="not the drawn questions"):
        gate("v1", root=repo, **{**v1_gate, "question_ids": drawn[1:]})
    undrawn = next(q for q in pool if q not in drawn)
    assert main(["run", "--questions", "v1", "--run-id", "2026-01", "--question-ids", undrawn, "--yes"]) == 3
    assert main(["run", "--questions", "v1", "--run-id", "2026-01", "--yes"]) == 0
    records = read_records(repo / "data" / "runs" / "2026-01" / "results.jsonl")
    assert {r["question_id"] for r in records} == set(drawn)
    assert records[0]["preregistration"]["draw"]["randomness"] == rec["beacon"]["randomness"]


def test_tampered_or_forged_draw_is_refused(repo):
    register(repo)
    base = git(repo, "rev-parse", "HEAD").strip()
    p = draws.draw_path("pilot-v0", repo)
    original = p.read_text()
    rec = json.loads(original)

    def check(edited, match):
        p.write_text(json.dumps(edited))
        assert not verify_prereg("pilot-v0", repo).ok
        with pytest.raises(PreregError, match=match):
            gate("pilot-v0", root=repo, **GATE)
        assert main(["draw", "verify", "pilot-v0"]) == 1

    check({**rec, "selected_questions": rec["selected_questions"][1:]}, "selected_questions differs")
    other = signed(TEST_ROUND, sk=12345)  # a valid-looking round from a key that is not the committed one
    check({**rec, "beacon": {**rec["beacon"], **{k: other[k] for k in ("randomness", "signature")}}}, "BLS")
    check({**rec, "beacon": {**rec["beacon"], "round": TEST_ROUND + 5000}}, "outside the committed rule")
    p.write_text(original)
    gate("pilot-v0", root=repo, **GATE)
    assert main(["draw", "verify", "--all"]) == 0
    p.write_text(original.replace('"drawn_utc"', '"drawn_utc_"'))
    git(repo, "commit", "-qam", "edit the draw record")
    assert main(["check-immutable", "--base", base]) == 1


def test_fallback_draw_is_recorded_and_checked_online(repo):
    register(repo, draw=False)
    skipped = FakeDrand.publishing(TEST_ROUND + 3, latest=TEST_ROUND + 10)
    rec = record_test_draw(repo, client=skipped, commit=False)
    assert rec["beacon"]["round"] == TEST_ROUND + 3 and rec["beacon"]["fallback_used"]
    assert skipped.asked == [TEST_ROUND, TEST_ROUND + 1, TEST_ROUND + 2, TEST_ROUND + 3]
    offline = verify_draw("pilot-v0", repo)
    assert offline.ok and any("--online" in w for w in offline.warnings)
    assert verify_draw("pilot-v0", repo, online=True, client=skipped).ok
    late = FakeDrand.publishing(TEST_ROUND, TEST_ROUND + 3)  # the committed round turns out to exist
    rep = verify_draw("pilot-v0", repo, online=True, client=late)
    assert not rep.ok and any("must use it" in e for e in rep.errors)


def test_standalone_verifier_needs_only_the_published_files(repo, tmp_path):
    m = register(repo)
    kit = tmp_path / "kit"
    kit.mkdir()
    for src in (
        repo / "ledger" / "draw.py",
        repo / "ledger" / "verify_draw.py",
        repo / "preregistration" / "pilot-v0" / "canonical.json",
        draws.draw_path("pilot-v0", repo),
    ):
        shutil.copy(src, kit / src.name)
    h = m["files"]["canonical.json"]

    def run(*extra):
        return subprocess.run(
            [
                sys.executable,
                "verify_draw.py",
                "--canonical",
                "canonical.json",
                "--draw",
                "pilot-v0.json",
                *extra,
            ],
            cwd=kit,
            capture_output=True,
            text=True,
            env={"PATH": "/usr/bin:/bin"},
        )

    ok = run("--expect-sha256", h)
    assert ok.returncode == 0, ok.stdout + ok.stderr
    assert "signature: verified" in ok.stdout and f"beacon round {TEST_ROUND}" in ok.stdout
    assert ", ".join(PILOT_QUESTIONS) in ok.stdout
    assert run("--expect-sha256", "0" * 64).returncode == 1
    (kit / "draw.py").write_text((kit / "draw.py").read_text() + "\n# a different algorithm file\n")
    bad = run()
    assert bad.returncode == 1 and "not the registered algorithm" in bad.stdout


def test_cli_round_and_plan(repo, capsys):
    t = D.utc(TEST_ROUND_TIME)
    assert main(["draw", "round", "--at", t, "--questions", "pilot-v0"]) == 0
    assert f"round {TEST_ROUND} is scheduled for {t}" in capsys.readouterr().out
    assert main(["draw", "plan", "--questions", "v1"]) == 0
    out = capsys.readouterr().out
    assert "owner-001  (+ competitors-002)" in out and "excluded owner-002" in out
    assert "owner: draw 7 of 7 units" in out


def test_site_publishes_the_draw_and_the_tools(repo):
    register(repo)
    assert main(["site", "--out", str(repo / "_site")]) == 0
    index = json.loads((repo / "_site" / "data" / "index.json").read_text())
    d = index["preregistrations"][0]["draw"]
    assert d["round"] == TEST_ROUND and d["selected_questions"] == PILOT_QUESTIONS
    out = repo / "_site" / "downloads" / "prereg"
    assert (out / "draws" / "pilot-v0.json").read_bytes() == draws.draw_path("pilot-v0", repo).read_bytes()
    assert (out / "tools" / "draw.py").read_bytes() == (repo / "ledger" / "draw.py").read_bytes()
    assert (out / "tools" / "verify_draw.py").exists()
