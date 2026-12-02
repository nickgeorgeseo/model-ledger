"""Committed random draws (METHODOLOGY.md §2a): the registered spec, the once-written record, and its checks.

The question set of a version is a pool. At registration, `draw.yaml` (also inside canonical.json, so under
the posted hash) fixes the pool's draw units, how many to draw per category, the exact future drand round,
the fallback rule, and the SHA-256 of ledger/draw.py, the algorithm. After that round is published,
`ledger draw record <version>` fetches it, checks its BLS signature against the committed public key,
applies the algorithm, and writes preregistration/draws/<version>.json once. `ledger run` asks exactly the
drawn questions and nothing else.
"""

from __future__ import annotations

import json
import re
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

from . import draw as D
from .questions import CATEGORIES, Question
from .render import RenderedItem, SkippedItem
from .util import repo_root, sha256_hex, utc_now_iso
from .verify_draw import DrandClient, DrawReport, verify_record

DRAW_FILE = "draw.yaml"
EXCLUSIONS_FILE = "exclusions.yaml"
DRAWS_DIR = "draws"
ALGORITHM_PATH = "ledger/draw.py"
TEST_VECTOR_RANDOMNESS = "00" * 32
ELIGIBILITY_RULE = (
    "A question is in the draw pool only if it renders at least one item for every model in scope. A question "
    "and every question that mirrors it (mirror_of) form one draw unit, in the stratum (category) of the "
    "question mirrored. If the mirrored question is excluded, its whole unit is excluded; an excluded mirror is "
    "dropped from its unit."
)
_BEACON_KEYS = ("type", "network", "chain_hash", "public_key", "scheme", "genesis_time", "period_s", "relays")


class DrawConfigError(ValueError):
    pass


class DrawRecordError(RuntimeError):
    pass


# Indirections so tests can supply a fake beacon and clock.
def _client(beacon_spec: dict[str, Any]) -> Any:
    return DrandClient(beacon_spec)


def _now() -> float:
    return time.time()


# --- configuration ------------------------------------------------------------------------------
def draw_config(run_cfg: dict[str, Any], version: str) -> dict[str, Any]:
    """The draw settings for one version from config/run.yaml `draw`, validated."""
    d = run_cfg.get("draw")
    if not isinstance(d, dict):
        raise DrawConfigError("config/run.yaml has no `draw` section (METHODOLOGY.md §2a)")
    per = (d.get("versions") or {}).get(version)
    if not isinstance(per, dict):
        raise DrawConfigError(
            f"config/run.yaml has no draw.versions.{version} entry: every version needs a committed draw "
            "(round and select)"
        )
    beacon = {k: d.get("beacon", {}).get(k) for k in _BEACON_KEYS}
    beacon["round"] = per.get("round")
    cfg = {
        "beacon": beacon,
        "fallback": dict(d.get("fallback") or {}),
        "min_lead_hours": d.get("min_lead_hours"),
        "select": per.get("select"),
    }
    errors = validate_config(cfg)
    if errors:
        raise DrawConfigError(f"config/run.yaml draw ({version}) is invalid:\n  " + "\n  ".join(errors))
    return cfg


def validate_config(cfg: dict[str, Any]) -> list[str]:
    b, fb, errs = cfg["beacon"], cfg["fallback"], []
    if b["type"] != "drand":
        errs.append(f"beacon.type {b['type']!r}: only 'drand' is supported")
    if b["scheme"] not in D.SCHEMES:
        errs.append(f"beacon.scheme {b['scheme']!r}: supported {sorted(D.SCHEMES)}")
    if not isinstance(b["chain_hash"], str) or not D.HEX64.match(b["chain_hash"]):
        errs.append("beacon.chain_hash must be 64 lowercase hex characters")
    if not isinstance(b["public_key"], str) or not re.fullmatch(r"[0-9a-f]{192}", b["public_key"]):
        errs.append("beacon.public_key must be 192 lowercase hex characters (a compressed G2 point)")
    for k in ("genesis_time", "period_s"):
        if not isinstance(b[k], int) or isinstance(b[k], bool) or b[k] <= 0:
            errs.append(f"beacon.{k} must be a positive integer")
    relays = b["relays"]
    if (
        not isinstance(relays, list)
        or not relays
        or not all(isinstance(r, str) and r.startswith("https://") for r in relays)
    ):
        errs.append("beacon.relays must be a non-empty list of https:// URLs")
    r = b["round"]
    if r is not None and (not isinstance(r, int) or isinstance(r, bool) or r < 1):
        errs.append(f"round {r!r} must be a positive integer, or null in a draft")
    for k in ("skip_window_rounds", "void_after_hours"):
        v = fb.get(k)
        if not isinstance(v, int) or isinstance(v, bool) or v < 1:
            errs.append(f"fallback.{k} must be a positive integer")
    lead = cfg["min_lead_hours"]
    if not isinstance(lead, int | float) or isinstance(lead, bool) or lead < 0:
        errs.append("min_lead_hours must be a non-negative number")
    sel = cfg["select"]
    if sel != "all":
        if not isinstance(sel, dict) or set(sel) != set(CATEGORIES):
            errs.append(f"select must be 'all' or a mapping with exactly these keys: {list(CATEGORIES)}")
        else:
            for c, v in sel.items():
                if v != "all" and (not isinstance(v, int) or isinstance(v, bool) or v < 0):
                    errs.append(f"select.{c} must be 'all' or a non-negative integer, not {v!r}")
    return errs


# --- the pool -----------------------------------------------------------------------------------
def build_pool(
    questions: list[Question], items: list[RenderedItem], skipped: list[SkippedItem], model_ids: list[str]
) -> tuple[dict[str, list[dict[str, Any]]], list[dict[str, str]]]:
    """(strata {category: [{unit, questions}]}, excluded [{question, reason}]) under ELIGIBILITY_RULE."""
    by_id = {q.id: q for q in questions}
    rendered = {(it.model_id, it.question_id) for it in items}
    why = {(s.model_id, s.question_id): s.reason for s in skipped}
    ineligible: dict[str, str] = {}
    for q in questions:
        missing = [m for m in model_ids if (m, q.id) not in rendered]
        reasons = {why.get((m, q.id), "no items") for m in missing}
        if missing and len(missing) == len(model_ids) and len(reasons) == 1:
            ineligible[q.id] = f"renders for no model in scope ({reasons.pop()})"
        elif missing:
            ineligible[q.id] = "does not render for every model in scope: " + "; ".join(
                f"{m} ({why.get((m, q.id), 'no items')})" for m in missing
            )

    def root_of(qid: str) -> str:
        seen = set()
        while by_id[qid].mirror_of and by_id[qid].mirror_of in by_id and qid not in seen:
            seen.add(qid)
            qid = by_id[qid].mirror_of
        return qid

    units: dict[str, list[str]] = defaultdict(list)
    for q in questions:
        units[root_of(q.id)].append(q.id)
    strata: dict[str, list[dict[str, Any]]] = {c: [] for c in CATEGORIES}
    excluded: list[dict[str, str]] = []
    for rid in sorted(units):
        members = sorted(units[rid])
        if rid in ineligible:
            for m in members:
                reason = ineligible.get(m) if m == rid else f"mirrors {rid}, which is excluded"
                excluded.append({"question": m, "reason": reason})
            continue
        keep = []
        for m in members:
            if m in ineligible:
                excluded.append({"question": m, "reason": ineligible[m]})
            else:
                keep.append(m)
        strata[by_id[rid].category].append({"unit": rid, "questions": keep})
    return strata, sorted(excluded, key=lambda e: e["question"])


def resolve_select(select_cfg: Any, strata: dict[str, list[dict[str, Any]]]) -> dict[str, int]:
    out = {}
    for c in CATEGORIES:
        want = select_cfg if select_cfg == "all" else select_cfg[c]
        n = len(strata[c])
        k = n if want == "all" else int(want)
        if k > n:
            raise DrawConfigError(f"select.{c} = {k}, but the pool has only {n} eligible units in {c}")
        if n and k < 1:
            raise DrawConfigError(
                f"select.{c} = 0: Rule 1 needs every category asked; draw at least one of its {n} units"
            )
        out[c] = k
    return out


def prompt_bounds(
    strata: dict[str, list[dict[str, Any]]],
    select: dict[str, int],
    items: list[RenderedItem],
    model_ids: list[str],
) -> dict[str, int]:
    """Per model, the most prompts any draw can select: the select[s] units with the most prompts in each
    stratum. The baseline design corrects for this many prompts, so its alpha holds whatever is drawn."""
    per: dict[tuple[str, str], int] = defaultdict(int)
    for it in items:
        per[(it.model_id, it.question_id)] += len(it.prompts)
    out = {}
    for m in model_ids:
        total = 0
        for s, units in strata.items():
            sizes = sorted((sum(per[(m, q)] for q in u["questions"]) for u in units), reverse=True)
            total += sum(sizes[: select[s]])
        out[m] = total
    return out


def build_draw_doc(
    version: str,
    questions: list[Question],
    items: list[RenderedItem],
    skipped: list[SkippedItem],
    model_ids: list[str],
    run_cfg: dict[str, Any],
    root: Path | None = None,
) -> dict[str, Any]:
    """The registered draw spec (draw.yaml and canonical.json `draw`)."""
    cfg = draw_config(run_cfg, version)
    strata, excluded = build_pool(questions, items, skipped, model_ids)
    select = resolve_select(cfg["select"], strata)
    algo = ((root or repo_root()) / ALGORITHM_PATH).read_bytes()
    beacon = dict(cfg["beacon"])
    r = beacon["round"]
    beacon["round_time_utc"] = D.utc(D.round_time(beacon, r)) if r else None
    doc = {
        "algorithm": D.ALGORITHM,
        "algorithm_code": {"path": ALGORITHM_PATH, "sha256": sha256_hex(algo)},
        "algorithm_description": (D.__doc__ or "").strip(),
        "prereg_version": version,
        "beacon": beacon,
        "beacon_value": (
            "randomness: the round's 32-byte value, which equals SHA-256(signature); the BLS signature is checked "
            "against public_key over SHA-256(round as an 8-byte big-endian integer)"
        ),
        "fallback": {
            **cfg["fallback"],
            "rule": (
                "Use round R. If R is never published (a later round is published and no relay serves R), use the "
                "first published round r with R < r <= R + skip_window_rounds. If no round in that range is "
                "published, or none is void_after_hours after R's scheduled time, the draw is void: no run may "
                "use this version, and the pool is registered again as a new version with a new round."
            ),
        },
        "min_lead_hours": cfg["min_lead_hours"],
        "pool": {
            "eligibility_rule": ELIGIBILITY_RULE,
            "units": {c: len(strata[c]) for c in CATEGORIES},
            "strata": strata,
            "excluded": excluded,
        },
        "select": select,
        "max_prompts_per_model": prompt_bounds(strata, select, items, model_ids),
    }
    doc["test_vector"] = {
        "randomness": TEST_VECTOR_RANDOMNESS,
        "selected_questions": D.draw(doc, TEST_VECTOR_RANDOMNESS)["selected_questions"],
    }
    return doc


def exclusion_rules(draw_doc: dict[str, Any]) -> dict[str, Any]:
    """Every rule that removes a question, prompt, model, or outcome from what is asked or scored."""
    from .analyze import baseline

    return {
        "draw_pool": {"rule": ELIGIBILITY_RULE, "excluded": draw_doc["pool"]["excluded"]},
        "questions_asked": (
            "Only the drawn questions are asked (preregistration/draws/<version>.json). `ledger run` refuses any "
            "other set of questions."
        ),
        "rendering": (
            "An item that cannot be rendered for a model (for example {owner_person} with no approved names) is "
            "not sent; it is listed in prompts.jsonl with the reason."
        ),
        "models": (
            "Only models in run_params.yaml models_in_scope may be run. A run may cover a subset of them (for "
            "example with --skip-missing-keys when an API key is missing); each run's manifest lists the models "
            "it ran."
        ),
        "records": (
            "Refusals, errors, timeouts, empty answers, and provider blocks are recorded, never dropped. "
            "Text-based scores use only calls with status ok and non-empty text; counts of every status are "
            "published."
        ),
        "baseline_rates": {
            "rule": "Outcomes with these labels are kept in the published distribution but excluded from every rate.",
            "excluded_labels": sorted(baseline.EXCLUDED),
        },
        "judges": "Unparseable judge outputs are excluded from scores and counted; every raw judge output is published.",
    }


def registration_errors(draw_doc: dict[str, Any], now: float, version: str) -> list[str]:
    b = draw_doc["beacon"]
    lead = draw_doc["min_lead_hours"]
    if not b.get("round"):
        earliest = D.round_at(b, now + lead * 3600)
        return [
            f"config/run.yaml draw.versions.{version}.round is not set. Choose a round at least {lead} hours "
            f"ahead, so the canonical hash can be posted before it exists (earliest now: {earliest}, at "
            f"{D.utc(D.round_time(b, earliest))}; `ledger draw round --at <UTC time>`)."
        ]
    t = D.round_time(b, b["round"])
    if t < now + lead * 3600:
        return [
            f"beacon round {b['round']} is scheduled for {D.utc(t)}, less than {lead} hours from now; choose a "
            "later round so the canonical hash is public before the round exists"
        ]
    return []


# --- the record ---------------------------------------------------------------------------------
def draws_dir(root: Path | None = None) -> Path:
    return (root or repo_root()) / "preregistration" / DRAWS_DIR


def draw_path(version: str, root: Path | None = None) -> Path:
    return draws_dir(root) / f"{version}.json"


def load_record(version: str, root: Path | None = None) -> dict[str, Any] | None:
    p = draw_path(version, root)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def drawn_question_ids(version: str, root: Path | None = None) -> list[str] | None:
    rec = load_record(version, root)
    return list(rec["selected_questions"]) if rec else None


def _canonical(version: str, root: Path) -> bytes:
    from .prereg import CANONICAL, prereg_dir

    return (prereg_dir(version, root) / CANONICAL).read_bytes()


def _posted_too_late(ext: dict[str, Any], spec: dict[str, Any]) -> str | None:
    target = D.utc(D.round_time(spec["beacon"], spec["beacon"]["round"]))
    if str(ext.get("posted_date")) > target[:10]:
        return (
            f"the canonical hash was posted on {ext.get('posted_date')}, after beacon round "
            f"{spec['beacon']['round']} ({target}): the commitment must precede the randomness"
        )
    return None


def record_draw(
    version: str, *, root: Path | None = None, client: Any = None, now: float | None = None, log=print
) -> dict[str, Any]:
    """Fetch the committed round, apply the algorithm, and write preregistration/draws/<version>.json once."""
    from . import prereg

    root = root or repo_root()
    m = prereg.load_manifest(version, root)
    if m.get("status") != "registered":
        raise DrawRecordError(f"{version} is a draft; draws happen only for registered versions")
    path = draw_path(version, root)
    if path.exists():
        raise DrawRecordError(f"{path.relative_to(root)} already exists; a draw is recorded once")
    rep = prereg.verify_prereg(version, root)
    if not rep.ok:
        raise DrawRecordError(
            f"pre-registration {version} failed verification:\n  " + "\n  ".join(rep.errors)
        )
    ext = prereg.load_external(version, root)
    if ext is None:
        raise DrawRecordError(
            f"no externally posted hash is recorded for {version}. Post the canonical.json SHA-256 and run "
            "`ledger record-external-hash` before the beacon round: the commitment must be public first."
        )
    canon = _canonical(version, root)
    spec = json.loads(canon)["draw"]
    bspec = spec["beacon"]
    late = _posted_too_late(ext, spec)
    if late:
        raise DrawRecordError(late)
    client = client or _client(bspec)
    problems = client.check_chain()
    if problems:
        raise DrawRecordError("the relays do not serve the committed chain:\n  " + "\n  ".join(problems))
    beacon, how = D.resolve_round(spec, client.get_round, client.latest_round, _now() if now is None else now)
    errs = D.check_beacon(bspec, beacon)
    if errs:
        raise DrawRecordError("beacon round failed verification: " + "; ".join(errs))
    result = D.draw(spec, beacon["randomness"])
    record = {
        "prereg_version": version,
        "canonical_sha256": sha256_hex(canon),
        "combined_sha256": m["combined_sha256"],
        "algorithm": D.ALGORITHM,
        "beacon": {
            "type": bspec["type"],
            "network": bspec["network"],
            "chain_hash": bspec["chain_hash"],
            "round_target": how["round_target"],
            "round": beacon["round"],
            "round_time_utc": D.utc(D.round_time(bspec, beacon["round"])),
            "fallback_used": how["fallback_used"],
            "fallback_reason": how.get("fallback_reason"),
            "randomness": beacon["randomness"],
            "signature": beacon["signature"],
            "served_by": beacon.get("served_by", []),
        },
        "external_hash": {"where": ext.get("where"), "posted_date": ext.get("posted_date")},
        "ranking": result["ranking"],
        "selected_units": result["selected_units"],
        "selected_questions": result["selected_questions"],
        "drawn_utc": utc_now_iso(),
        "how_to_verify": "docs/HOW_TO_VERIFY.md: python -m ledger.verify_draw --canonical ... --draw ...",
    }
    check = verify_record(
        canon,
        record,
        expected_canonical_sha256=ext.get("sha256"),
        algorithm_source=Path(D.__file__).read_bytes(),
    )
    if not check.ok:
        raise DrawRecordError("the draw failed its own verification:\n  " + "\n  ".join(check.errors))
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "x", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(record, indent=2, ensure_ascii=False) + "\n")
    log(
        f"recorded {path.relative_to(root)}: round {beacon['round']}"
        + (" (fallback)" if how["fallback_used"] else "")
        + f", {len(result['selected_questions'])} questions drawn: {', '.join(result['selected_questions'])}. Commit it."
    )
    return record


def verify_draw(
    version: str, root: Path | None = None, *, online: bool = False, client: Any = None
) -> DrawReport | None:
    """Recompute the recorded draw from canonical.json and the beacon. None if no draw is recorded."""
    from . import prereg

    root = root or repo_root()
    rec = load_record(version, root)
    if rec is None:
        return None
    ext = prereg.load_external(version, root)
    canon = _canonical(version, root)
    rep = verify_record(
        canon,
        rec,
        expected_canonical_sha256=(ext or {}).get("sha256"),
        algorithm_source=Path(D.__file__).read_bytes(),
        online=online,
        client=client,
    )
    if rec.get("prereg_version") != version:
        rep.fail(f"the draw record is for {rec.get('prereg_version')!r}, not {version}")
    m = prereg.load_manifest(version, root)
    if rec.get("combined_sha256") != m.get("combined_sha256"):
        rep.fail("the draw record names a different combined pre-registration hash")
    if ext is None:
        rep.fail("no externally posted hash is recorded, so the draw has no public commitment before it")
    else:
        late = _posted_too_late(ext, json.loads(canon)["draw"])
        if late:
            rep.fail(late)
    return rep


def all_recorded(root: Path | None = None) -> list[str]:
    d = draws_dir(root)
    return sorted(p.stem for p in d.glob("*.json")) if d.is_dir() else []
