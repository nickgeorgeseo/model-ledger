"""The committed random draw (METHODOLOGY.md §2a): which questions of a registered pool are asked.

This file is the algorithm. Its SHA-256 is registered in draw.yaml and canonical.json, so it cannot change
under a registered version. It needs only the Python standard library, plus `py_ecc` for the beacon's BLS
signature check, so anyone can run it outside this project (with verify_draw.py; docs/HOW_TO_VERIFY.md).

Everything below is fixed at registration, before the beacon round exists:

  pool      one stratum per category, each a list of draw units. A unit is a question together with every
            question that mirrors it (`mirror_of`), so an owner question and its competitor mirror are
            always drawn together. A unit belongs to the stratum of the question it mirrors.
  select    how many units to draw from each stratum
  beacon    a drand chain (chain hash, public key, scheme, genesis time, period) and one round number R
  fallback  a window W (rounds) and a void deadline H (hours)

1. Round.   The draw uses round R. If R is never published (a later round is published and no relay serves
            R), it uses the first published round r with R < r <= R + W. If no round in [R, R + W] is
            published, or none is H hours after R's scheduled time, the draw is void: no run may use the
            version, and the pool must be registered again as a new version with a new round.
2. Value.   The round's `randomness`, 32 bytes as hex. It must equal SHA-256(signature), and the signature
            must verify against the committed public key. Scheme bls-unchained-g1-rfc9380: a BLS signature
            on G1 over SHA-256(round as an 8-byte big-endian integer), hashed to the curve with domain
            separation tag BLS_SIG_BLS12381G1_XMD:SHA-256_SSWU_RO_NUL_ (RFC 9380).
3. Rank.    For each unit u in stratum s:
                key(u) = SHA-256( randomness bytes || UTF-8("model-ledger/draw/v1\\n" + version + "\\n" + s + "\\n" + u) )
            Units are sorted by key as lowercase hex, ascending. A tie needs a SHA-256 collision; it would be
            broken by unit id.
4. Select.  The first select[s] units of each stratum. The drawn questions are every member of every selected
            unit, sorted by id.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Callable
from datetime import UTC, datetime
from functools import lru_cache
from typing import Any

ALGORITHM = "model-ledger/draw/v1"
SCHEMES = {"bls-unchained-g1-rfc9380": b"BLS_SIG_BLS12381G1_XMD:SHA-256_SSWU_RO_NUL_"}
HEX64 = re.compile(r"^[0-9a-f]{64}$")
HEX = re.compile(r"^(?:[0-9a-f]{2})+$")


class DrawError(ValueError):
    pass


class NotYetPublished(DrawError):
    """The round (or a fallback round) may still be published: try again later."""


class DrawVoid(DrawError):
    """The fallback rule cannot produce a round: no run may use this version."""


class SignatureCheckUnavailable(DrawError):
    """py_ecc is not installed, so the BLS signature could not be checked."""


# --- rounds -------------------------------------------------------------------------------------
def round_time(beacon: dict[str, Any], r: int) -> int:
    """Scheduled UNIX time of round r: genesis_time + (r - 1) * period."""
    if not isinstance(r, int) or r < 1:
        raise DrawError(f"round must be a positive integer, not {r!r}")
    return int(beacon["genesis_time"]) + (r - 1) * int(beacon["period_s"])


def round_at(beacon: dict[str, Any], unix_time: float) -> int:
    """The first round scheduled at or after unix_time."""
    g, p = int(beacon["genesis_time"]), int(beacon["period_s"])
    if unix_time <= g:
        return 1
    return int(-(-(unix_time - g) // p)) + 1


def utc(unix_time: float) -> str:
    return datetime.fromtimestamp(unix_time, UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def check_round_used(spec: dict[str, Any], r: int) -> list[str]:
    """Is round r one the rule allows? R itself, or a fallback round within the window."""
    target = spec["beacon"]["round"]
    window = int(spec["fallback"]["skip_window_rounds"])
    if not isinstance(r, int):
        return [f"round {r!r} is not an integer"]
    if r == target or target < r <= target + window:
        return []
    return [
        f"round {r} is outside the committed rule (round {target}, or up to {target + window} if it is skipped)"
    ]


def resolve_round(
    spec: dict[str, Any],
    get_round: Callable[[int], dict[str, Any] | None],
    latest_round: Callable[[], int | None],
    now: float,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Apply step 1. get_round(r) returns a verified beacon, or None when relays answer that r is not published.
    latest_round() returns the newest published round, or None. Returns (beacon, how it was chosen)."""
    b = spec["beacon"]
    target = b["round"]
    if not isinstance(target, int):
        raise DrawError("no beacon round is committed (a draft); register the version first")
    window = int(spec["fallback"]["skip_window_rounds"])
    deadline = round_time(b, target) + int(spec["fallback"]["void_after_hours"]) * 3600
    if now < round_time(b, target):
        raise NotYetPublished(
            f"round {target} is scheduled for {utc(round_time(b, target))}; it does not exist yet"
        )
    got = get_round(target)
    if got is not None:
        return got, {"round_target": target, "round_used": target, "fallback_used": False}
    latest = latest_round()
    if latest is None or latest < target:
        if now >= deadline:
            raise DrawVoid(
                f"round {target} was not published by {utc(deadline)} (latest published: {latest}); the draw is void"
            )
        raise NotYetPublished(f"round {target} is not published yet (latest published: {latest})")
    for r in range(target + 1, min(latest, target + window) + 1):
        got = get_round(r)
        if got is not None:
            return got, {
                "round_target": target,
                "round_used": r,
                "fallback_used": True,
                "fallback_reason": f"round {target} is not served by any relay while round {latest} is published",
            }
    if latest >= target + window or now >= deadline:
        raise DrawVoid(f"no round in [{target}, {target + window}] is published; the draw is void")
    raise NotYetPublished(f"round {target} was skipped and no later round up to {latest} is published yet")


# --- the beacon value ---------------------------------------------------------------------------
def beacon_message(r: int) -> bytes:
    return hashlib.sha256(r.to_bytes(8, "big")).digest()


@lru_cache(maxsize=256)
def _bls_valid(scheme: str, public_key: str, r: int, signature: str) -> bool:
    try:
        from py_ecc.bls.hash_to_curve import hash_to_G1
        from py_ecc.bls.point_compression import decompress_G1, decompress_G2
        from py_ecc.optimized_bls12_381 import FQ12, G2, curve_order, is_inf, multiply, neg
        from py_ecc.optimized_bls12_381.optimized_pairing import final_exponentiate, miller_loop
    except ImportError as e:
        raise SignatureCheckUnavailable(
            "py_ecc is not installed (pip install py_ecc), so the BLS signature was not checked"
        ) from e
    pk_b, sig_b = bytes.fromhex(public_key), bytes.fromhex(signature)
    if len(pk_b) != 96 or len(sig_b) != 48:
        return False
    try:
        pk = decompress_G2((int.from_bytes(pk_b[:48], "big"), int.from_bytes(pk_b[48:], "big")))
        sig = decompress_G1(int.from_bytes(sig_b, "big"))
        if is_inf(pk) or is_inf(sig):
            return False
        if not (is_inf(multiply(pk, curve_order)) and is_inf(multiply(sig, curve_order))):
            return False
        h = hash_to_G1(beacon_message(r), SCHEMES[scheme], hashlib.sha256)
        # e(sig, G2) == e(H(m), pk)  <=>  e(sig, -G2) * e(H(m), pk) == 1
        return (
            final_exponentiate(
                miller_loop(neg(G2), sig, final_exponentiate=False)
                * miller_loop(pk, h, final_exponentiate=False)
            )
            == FQ12.one()
        )
    except Exception:  # any malformed point is an invalid signature
        return False


def check_beacon(beacon_spec: dict[str, Any], b: dict[str, Any], *, signature: bool = True) -> list[str]:
    """Step 2. Errors for one round {round, randomness, signature}; empty if it is valid for this chain.
    Raises SignatureCheckUnavailable if signature=True and py_ecc is missing."""
    r, rnd, sig = b.get("round"), b.get("randomness"), b.get("signature")
    errs = []
    if not isinstance(r, int) or r < 1:
        errs.append(f"round {r!r} is not a positive integer")
    if not isinstance(rnd, str) or not HEX64.match(rnd):
        errs.append("randomness is not 64 lowercase hex characters")
    if not isinstance(sig, str) or not HEX.match(sig):
        errs.append("signature is not lowercase hex")
    if errs:
        return errs
    if hashlib.sha256(bytes.fromhex(sig)).hexdigest() != rnd:
        errs.append(f"round {r}: randomness is not SHA-256(signature)")
    if signature:
        scheme = beacon_spec.get("scheme")
        if scheme not in SCHEMES:
            errs.append(f"unsupported beacon scheme {scheme!r} (supported: {sorted(SCHEMES)})")
        elif not _bls_valid(scheme, beacon_spec["public_key"], r, sig):
            errs.append(f"round {r}: the BLS signature does not verify against the committed public key")
    return errs


# --- ranking and selection ----------------------------------------------------------------------
def unit_key(randomness: str, version: str, stratum: str, unit: str) -> str:
    """Step 3."""
    label = f"{ALGORITHM}\n{version}\n{stratum}\n{unit}".encode()
    return hashlib.sha256(bytes.fromhex(randomness) + label).hexdigest()


def draw(spec: dict[str, Any], randomness: str) -> dict[str, Any]:
    """Steps 3 and 4. spec holds prereg_version, pool.strata {stratum: [{unit, questions}]}, and select."""
    if not HEX64.match(randomness):
        raise DrawError("randomness must be 64 lowercase hex characters")
    version = spec["prereg_version"]
    strata = spec["pool"]["strata"]
    select = spec["select"]
    if set(select) != set(strata):
        raise DrawError(f"select names {sorted(select)} but the pool has strata {sorted(strata)}")
    ranking: dict[str, list[dict[str, str]]] = {}
    selected_units: dict[str, list[str]] = {}
    questions: list[str] = []
    for s in sorted(strata):
        members = {u["unit"]: list(u["questions"]) for u in strata[s]}
        keyed = sorted((unit_key(randomness, version, s, u), u) for u in members)
        k = select[s]
        if not isinstance(k, int) or not 0 <= k <= len(keyed):
            raise DrawError(f"select[{s}] = {k!r}, but the stratum has {len(keyed)} units")
        ranking[s] = [{"unit": u, "key": key} for key, u in keyed]
        selected_units[s] = [u for _, u in keyed[:k]]
        for u in selected_units[s]:
            questions.extend(members[u])
    return {"ranking": ranking, "selected_units": selected_units, "selected_questions": sorted(questions)}
