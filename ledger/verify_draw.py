"""Recompute a committed question draw from its published inputs. Standard library only (plus py_ecc for the
BLS signature check), so it runs outside this project too:

    python verify_draw.py --canonical canonical.json --draw v1.json [--online] [--expect-sha256 <posted hash>]

Put draw.py next to this file (or run it from a clone as `python -m ledger.verify_draw`). It checks that:

  1. canonical.json hashes to the posted SHA-256 (--expect-sha256) and to the hash the draw record names;
  2. this draw.py is byte-for-byte the algorithm registered in canonical.json, and reproduces its test vector;
  3. the beacon round used is the committed round, or a fallback the committed rule allows;
  4. the round's randomness is SHA-256 of its signature, and the BLS signature verifies against the committed
     drand public key (so the relay that served it does not have to be trusted);
  5. with --online, the drand relays serve the same round today, and, if a fallback was used, still do not
     serve the committed round;
  6. ranking every unit with that randomness gives exactly the recorded ranking and selected questions.

It also prints the round's scheduled time: the canonical hash must have been posted publicly before it.
Exit status: 0 all checks passed, 1 a check failed, 2 the signature could not be checked (py_ecc missing).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import ssl
import sys
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# This file also runs standalone, outside the package's Python requirement. draw.py, the registered algorithm,
# uses datetime.UTC (Python 3.11+), so say so plainly instead of failing with an ImportError.
if sys.version_info < (3, 11):  # noqa: UP036
    sys.exit(f"verify_draw.py needs Python 3.11 or newer; this is Python {sys.version.split()[0]}.")

try:  # inside the ledger package
    from . import draw as D
except ImportError:  # run as a standalone script next to draw.py
    import draw as D  # type: ignore[no-redef]

USER_AGENT = "model-ledger-draw-verifier/1"
TEST_VECTOR_RANDOMNESS = "00" * 32


class BeaconUnreachable(RuntimeError):
    pass


# --- drand relays -------------------------------------------------------------------------------
def _tls() -> ssl.SSLContext:
    # Some Python builds (python.org on macOS) ship without CA certificates; use certifi's if it is installed.
    # TLS only protects availability here: every round is checked against the committed public key anyway.
    try:
        import certifi

        return ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        return ssl.create_default_context()


def http_get_json(url: str, timeout: float) -> tuple[int | None, Any]:
    """(HTTP status, parsed JSON or None). Status None means no answer; the second item is then the error."""
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout, context=_tls()) as r:
            body = r.read()
            try:
                return r.status, json.loads(body)
            except ValueError:
                return r.status, None
    except urllib.error.HTTPError as e:
        return e.code, None
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        hint = (
            " (this Python has no CA certificates: pip install certifi)"
            if "CERTIFICATE_VERIFY_FAILED" in str(e)
            else ""
        )
        return None, f"{type(e).__name__}: {getattr(e, 'reason', e)}{hint}"


class DrandClient:
    """Reads one drand chain from every listed relay. A round is accepted only if it verifies against the
    committed public key, so a relay cannot change the draw; at worst it can refuse to answer."""

    def __init__(
        self,
        beacon_spec: dict[str, Any],
        *,
        timeout: float = 10.0,
        check_signature: bool = True,
        fetch: Callable[[str, float], tuple[int | None, Any]] = http_get_json,
    ):
        self.spec = beacon_spec
        self.timeout = timeout
        self.check_signature = check_signature
        self.fetch = fetch
        self.network_errors: list[str] = []

    def _get(self, relay: str, path: str) -> tuple[int | None, Any]:
        status, obj = self.fetch(self._url(relay, path), self.timeout)
        if status is None:
            self.network_errors.append(f"{relay}: {obj or 'no answer'}")
        return status, obj

    def _why(self) -> str:
        return f" Network errors: {'; '.join(self.network_errors[-4:])}" if self.network_errors else ""

    def _url(self, relay: str, path: str) -> str:
        return f"{relay.rstrip('/')}/{self.spec['chain_hash']}/{path}"

    def check_chain(self) -> list[str]:
        """Compare every answering relay's chain info with the committed chain. Raises if none answer."""
        problems, answered = [], 0
        want = {
            "hash": self.spec["chain_hash"],
            "public_key": self.spec["public_key"],
            "genesis_time": self.spec["genesis_time"],
            "period": self.spec["period_s"],
            "schemeID": self.spec["scheme"],
        }
        for relay in self.spec["relays"]:
            status, info = self._get(relay, "info")
            if status != 200 or not isinstance(info, dict):
                continue
            answered += 1
            for k, v in want.items():
                if info.get(k) != v:
                    problems.append(f"{relay}: chain {k} is {info.get(k)!r}, committed {v!r}")
        if not answered:
            raise BeaconUnreachable("no drand relay answered for chain info." + self._why())
        return problems

    def get_round(self, r: int) -> dict[str, Any] | None:
        """The verified round with the relays that served it; None if at least two relays (or every relay, if
        fewer are listed) answer that it is not published and none serves it. Raises if relays do not answer."""
        good: dict[str, Any] | None = None
        served, not_found, invalid = [], 0, []
        for relay in self.spec["relays"]:
            status, obj = self._get(relay, f"public/{r}")
            if status == 200 and isinstance(obj, dict):
                cand = {k: obj.get(k) for k in ("round", "randomness", "signature")}
                errs = (
                    [f"asked for round {r}, got {cand['round']!r}"]
                    if cand["round"] != r
                    else D.check_beacon(self.spec, cand, signature=self.check_signature)
                )
                if errs:
                    invalid.append(f"{relay}: {'; '.join(errs)}")
                elif good is None or cand == good:
                    good = cand
                    served.append(relay)
                else:
                    invalid.append(f"{relay}: a different valid beacon for round {r}")
            elif status in (404, 425):
                not_found += 1
        if good is not None:
            return {**good, "served_by": served, "invalid_answers": invalid}
        if not_found >= min(2, len(self.spec["relays"])) and not invalid:
            return None
        raise BeaconUnreachable(
            f"round {r}: no relay served a valid beacon ({not_found} said not published"
            + (f"; invalid: {invalid}" if invalid else "")
            + ")."
            + self._why()
        )

    def latest_round(self) -> int | None:
        """The newest round any relay serves with a valid signature."""
        best = None
        for relay in self.spec["relays"]:
            status, obj = self._get(relay, "public/latest")
            if status != 200 or not isinstance(obj, dict):
                continue
            cand = {k: obj.get(k) for k in ("round", "randomness", "signature")}
            if not D.check_beacon(self.spec, cand, signature=self.check_signature):
                best = max(best or 0, cand["round"])
        return best


# --- verifying a draw record --------------------------------------------------------------------
@dataclass
class DrawReport:
    ok: bool = True
    signature_checked: bool = False
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    info: dict[str, Any] = field(default_factory=dict)

    def fail(self, msg: str) -> None:
        self.ok = False
        self.errors.append(msg)


def verify_record(
    canonical_bytes: bytes,
    record: dict[str, Any],
    *,
    expected_canonical_sha256: str | None = None,
    algorithm_source: bytes | None = None,
    online: bool = False,
    client: Any = None,
) -> DrawReport:
    rep = DrawReport()
    canon_sha = hashlib.sha256(canonical_bytes).hexdigest()
    rep.info["canonical_sha256"] = canon_sha
    if expected_canonical_sha256 and expected_canonical_sha256.strip().lower() != canon_sha:
        rep.fail(f"canonical.json hashes to {canon_sha}, not the posted {expected_canonical_sha256}")
    if record.get("canonical_sha256") != canon_sha:
        rep.fail(
            f"the draw record is for canonical.json {record.get('canonical_sha256')}, not this file ({canon_sha})"
        )
    spec = json.loads(canonical_bytes).get("draw")
    if not isinstance(spec, dict):
        rep.fail("canonical.json commits to no draw")
        return rep
    if spec.get("algorithm") != D.ALGORITHM:
        rep.fail(
            f"canonical.json uses algorithm {spec.get('algorithm')!r}; this verifier implements {D.ALGORITHM}"
        )
        return rep
    registered = (spec.get("algorithm_code") or {}).get("sha256")
    if algorithm_source is not None:
        mine = hashlib.sha256(algorithm_source).hexdigest()
        if mine != registered:
            rep.fail(f"this draw.py ({mine[:16]}…) is not the registered algorithm ({str(registered)[:16]}…)")
    tv = spec.get("test_vector") or {}
    try:
        reproduced = D.draw(spec, tv.get("randomness", TEST_VECTOR_RANDOMNESS))["selected_questions"]
    except (D.DrawError, KeyError, TypeError) as e:
        rep.fail(f"the committed draw spec is malformed: {e}")
        return rep
    if reproduced != tv.get("selected_questions"):
        rep.fail("this draw.py does not reproduce the registered test vector")

    bspec = spec["beacon"]
    target = bspec.get("round")
    if not isinstance(target, int):
        rep.fail("canonical.json commits to no beacon round (a draft)")
        return rep
    b = record.get("beacon") or {}
    if b.get("chain_hash") != bspec["chain_hash"]:
        rep.fail(f"the record uses chain {b.get('chain_hash')}, committed {bspec['chain_hash']}")
    if b.get("round_target") != target:
        rep.fail(f"the record names target round {b.get('round_target')}, committed {target}")
    used = b.get("round")
    for e in D.check_round_used(spec, used):
        rep.fail(e)
    if (used != target) != bool(b.get("fallback_used")):
        rep.fail("fallback_used does not match the rounds recorded")
    beacon = {"round": used, "randomness": b.get("randomness"), "signature": b.get("signature")}
    try:
        errs = D.check_beacon(bspec, beacon)
        rep.signature_checked = True
    except D.SignatureCheckUnavailable as e:
        rep.warnings.append(str(e))
        errs = D.check_beacon(bspec, beacon, signature=False)
    for e in errs:
        rep.fail(e)
    if isinstance(used, int):
        rep.info["round"] = used
        rep.info["round_time_utc"] = D.utc(D.round_time(bspec, used))
    rep.info["round_target_time_utc"] = D.utc(D.round_time(bspec, target))

    if online:
        client = client or DrandClient(bspec, check_signature=rep.signature_checked)
        try:
            for p in client.check_chain():
                rep.fail(p)
            served = client.get_round(used) if isinstance(used, int) else None
            if served is None:
                rep.fail(f"no relay serves round {used} today")
            elif served["randomness"] != beacon["randomness"]:
                rep.fail(f"relays serve different randomness for round {used} than the record")
            else:
                rep.info["served_by"] = served["served_by"]
            if used != target and client.get_round(target) is not None:
                rep.fail(f"round {target} is published, so the draw must use it, not fallback round {used}")
        except BeaconUnreachable as e:
            rep.fail(f"online check incomplete: {e}")
    elif used != target:
        rep.warnings.append(
            f"a fallback round was used; run with --online to confirm round {target} is still not published"
        )

    if isinstance(beacon["randomness"], str) and D.HEX64.match(beacon["randomness"]):
        result = D.draw(spec, beacon["randomness"])
        for k in ("ranking", "selected_units", "selected_questions"):
            if result[k] != record.get(k):
                rep.fail(f"recomputed {k} differs from the record")
        rep.info["selected_questions"] = result["selected_questions"]
    return rep


def print_report(rep: DrawReport, out=sys.stdout) -> None:
    i = rep.info
    print(f"canonical.json SHA-256 {i.get('canonical_sha256')}", file=out)
    if "round" in i:
        print(f"beacon round {i['round']}, scheduled {i.get('round_time_utc')}", file=out)
    if i.get("selected_questions") is not None:
        print(
            f"drawn questions ({len(i['selected_questions'])}): {', '.join(i['selected_questions'])}",
            file=out,
        )
    print(
        f"signature: {'verified (BLS, committed public key)' if rep.signature_checked else 'NOT checked'}",
        file=out,
    )
    for e in rep.errors:
        print(f"  - {e}", file=out)
    for w in rep.warnings:
        print(f"  ! {w}", file=out)
    print(
        f"Check that the canonical hash was posted publicly before {i.get('round_target_time_utc')}: "
        "a commitment posted after the round proves nothing.",
        file=out,
    )
    print("OK" if rep.ok and rep.signature_checked else ("FAIL" if not rep.ok else "INCOMPLETE"), file=out)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description="Recompute a Model Ledger question draw from its published inputs."
    )
    p.add_argument("--canonical", required=True, help="canonical.json of the pre-registration")
    p.add_argument("--draw", required=True, help="the draw record (preregistration/draws/<version>.json)")
    p.add_argument("--expect-sha256", help="the canonical.json SHA-256 that was posted publicly")
    p.add_argument("--online", action="store_true", help="also fetch the round from the drand relays")
    a = p.parse_args(argv)
    rep = verify_record(
        Path(a.canonical).read_bytes(),
        json.loads(Path(a.draw).read_text(encoding="utf-8")),
        expected_canonical_sha256=a.expect_sha256,
        algorithm_source=Path(D.__file__).read_bytes(),
        online=a.online,
    )
    print_report(rep)
    return 1 if not rep.ok else (0 if rep.signature_checked else 2)


if __name__ == "__main__":
    sys.exit(main())
