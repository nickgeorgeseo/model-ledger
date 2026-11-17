"""Command line interface: `ledger <command>`. Run `ledger <command> --help` for options."""

from __future__ import annotations

import argparse
import asyncio
import json
import subprocess
import sys
from pathlib import Path

from .config import load_registry, load_run_config, validate_registry
from .prereg import PreregError
from .questions import load_question_set, validate_question_set
from .util import current_month_id, repo_root


def _err(msg: str) -> None:
    print(f"error: {msg}", file=sys.stderr)


# --- run ------------------------------------------------------------------------------------------
def cmd_run(a: argparse.Namespace) -> int:
    from . import prereg
    from .runner import Runner, RunOptions

    root = repo_root()
    reg = load_registry()
    run_cfg = load_run_config()
    qs = a.questions or run_cfg["question_set"]
    samples = a.samples if a.samples is not None else int(run_cfg["samples"])
    temperature = a.temperature if a.temperature is not None else run_cfg["temperature"]
    max_tokens = a.max_tokens if a.max_tokens is not None else int(run_cfg["max_tokens"])
    system_prompt = a.system_prompt if a.system_prompt is not None else run_cfg["system_prompt"]
    cost_cap = a.cost_cap if a.cost_cap is not None else float(run_cfg["cost_cap_usd"])

    # With a pre-registration, "all" means the registered scope.
    has_prereg = (prereg.prereg_dir(qs, root) / prereg.MANIFEST).exists()
    if a.models in ("all", "") and has_prereg:
        model_spec = ",".join(prereg.registered_model_ids(qs, root))
    else:
        model_spec = a.models
    try:
        models = reg.select(model_spec)
        questions = load_question_set(qs)
    except (ValueError, FileNotFoundError) as e:
        _err(str(e))
        return 2
    if a.question_ids:
        wanted = {x.strip() for x in a.question_ids.split(",")}
        questions = [q for q in questions if q.id in wanted]
        if not questions:
            _err("no questions match --question-ids")
            return 2
    opts = RunOptions(
        run_id=a.run_id or current_month_id(),
        question_set=qs,
        samples=samples,
        temperature=temperature,
        max_tokens=max_tokens,
        system_prompt=system_prompt,
        cost_cap_usd=cost_cap,
        label=a.label,
        dry_run=a.dry_run,
        retry_errors=a.retry_errors,
        allow_unpriced=a.allow_unpriced,
        skip_missing_keys=a.skip_missing_keys,
    )
    runner = Runner(opts, reg, questions, run_cfg)
    gate_kwargs = dict(
        selected_model_ids=[m.id for m in models],
        samples=samples,
        temperature=temperature,
        max_tokens=max_tokens,
        system_prompt=system_prompt,
    )
    if a.dry_run:
        info = runner.dry_run(models, print_prompts=not a.quiet)
        try:
            ref = prereg.gate(qs, **gate_kwargs)
            print(
                f"  pre-registration: {ref['tag']} matches (combined {ref['combined_sha256'][:16]}…, signature: {ref['signature']})"
            )
        except PreregError as e:
            print("  pre-registration: a real run would be REFUSED:\n    " + str(e).replace("\n", "\n    "))
        if info["estimated_usd"] > cost_cap:
            print(f"  note: estimate exceeds the cost cap; a real run would stop at ${cost_cap:.2f}")
        return 0
    try:
        opts.prereg_ref = prereg.gate(qs, **gate_kwargs)
    except PreregError as e:
        _err(str(e))
        return 3
    print(
        f"pre-registration {opts.prereg_ref['tag']} verified (combined {opts.prereg_ref['combined_sha256'][:16]}…)",
        file=sys.stderr,
    )
    info = runner.dry_run(models, print_prompts=False) if not a.yes else None
    if info and info["estimated_usd"] > cost_cap:
        _err(
            f"estimated ${info['estimated_usd']:.2f} exceeds the cost cap ${cost_cap:.2f}; raise --cost-cap or pass --yes to run until the cap"
        )
        return 2
    manifest = asyncio.run(runner.run(models))
    print(
        json.dumps(
            {k: manifest[k] for k in ("run_id", "status", "record_count", "final_record_sha256", "cost_usd")},
            indent=2,
        )
    )
    return 0 if manifest["chain_ok"] else 1


# --- verify -------------------------------------------------------------------------------------
def cmd_verify(a: argparse.Namespace) -> int:
    from .verify import verify_run

    root = repo_root()
    dirs = [Path(p) for p in a.paths]
    if a.all:
        base = root / "data" / "runs"
        dirs = sorted(p for p in base.iterdir() if p.is_dir()) if base.exists() else []
    if not dirs:
        if a.all:
            print("no runs to verify")
            return 0
        _err("give a run directory (e.g. data/runs/2026-12) or --all")
        return 2
    ok = True
    for d in dirs:
        rep = verify_run(d)
        ok &= rep["ok"]
        mark = "OK  " if rep["ok"] else "FAIL"
        print(f"{mark} {d}: {rep['records']} records, final {str(rep['final_hash'])[:16]}…")
        for e in rep["errors"]:
            print(f"     - {e}")
        for w in rep["warnings"]:
            print(f"     ! {w}")
    return 0 if ok else 1


# --- validate -----------------------------------------------------------------------------------
def cmd_validate(a: argparse.Namespace) -> int:
    root = repo_root()
    ok = True
    versions = (
        [a.questions] if a.questions else sorted(p.name for p in (root / "questions").iterdir() if p.is_dir())
    )
    for v in versions:
        errs = validate_question_set(v)
        n = len(load_question_set(v, validate=False)) if not errs else 0
        print(f"{'OK  ' if not errs else 'FAIL'} questions/{v}" + (f" ({n} questions)" if n else ""))
        for e in errs:
            print(f"     - {e}")
        ok &= not errs
    errors, warnings = validate_registry(load_registry())
    print(f"{'OK  ' if not errors else 'FAIL'} config/models.yaml")
    for e in errors:
        print(f"     - {e}")
    for w in warnings:
        print(f"     ! {w}")
    ok &= not errors
    return 0 if ok else 1


# --- pre-registration ---------------------------------------------------------------------------
def cmd_preregister(a: argparse.Namespace) -> int:
    from . import prereg

    ids = [x.strip() for x in a.models.split(",")] if a.models and a.models != "all" else None
    try:
        prereg.preregister(
            a.version,
            model_ids=ids,
            draft=a.draft,
            allow_unsigned=a.allow_unsigned,
            tag_only=a.tag_only,
            trailer=a.trailer,
        )
    except PreregError as e:
        _err(str(e))
        return 3
    return 0


def cmd_verify_prereg(a: argparse.Namespace) -> int:
    from . import prereg

    versions = prereg.all_versions() if a.all else [a.version]
    if not versions or versions == [None]:
        print("no pre-registrations found" if a.all else "give a version or --all")
        return 0 if a.all else 2
    ok = True
    for v in versions:
        rep = prereg.verify_prereg(v, check_sources=a.sources, require_tag=not a.no_tag)
        ok &= rep.ok
        print(
            f"{'OK  ' if rep.ok else 'FAIL'} {v} [{rep.status}] combined {str(rep.combined_sha256)[:16]}…  tag {rep.tag}: "
            f"{'commit ' + rep.tag_commit[:12] if rep.tag_commit else 'absent'}"
            + (f", signature {rep.signature}" if rep.signature else "")
        )
        for e in rep.errors:
            print(f"     - {e}")
        for w in rep.warnings:
            print(f"     ! {w}")
    return 0 if ok else 1


# --- analysis -----------------------------------------------------------------------------------
def cmd_analyze(a: argparse.Namespace) -> int:
    from . import prereg
    from .analyze.embeddings import get_embedder
    from .analyze.pipeline import analyze

    root = repo_root()
    run_dir = root / "data" / "runs" / a.run
    mpath = run_dir / "manifest.json"
    if not mpath.exists():
        _err(f"no run at {run_dir}")
        return 2
    manifest = json.loads(mpath.read_text(encoding="utf-8"))
    pref = manifest.get("preregistration") or {}
    version = pref.get("version")
    if not version:
        _err("run has no pre-registration reference; it cannot be analyzed under Rule 3")
        return 3
    try:
        ref = prereg.scoring_gate(version)
    except PreregError as e:
        _err(str(e))
        return 3
    if ref["combined_sha256"] != pref.get("combined_sha256"):
        _err(
            f"run was collected under {pref.get('combined_sha256')} but {version} is now {ref['combined_sha256']}"
        )
        return 3
    reg = load_registry()
    run_cfg = load_run_config()
    scoring_cfg = prereg.load_prereg_yaml(version, "scoring.yaml")
    jdoc = prereg.load_prereg_yaml(version, "judges.yaml")
    judge_cfg = {
        "panel_size": jdoc["panel_size"],
        "temperature": jdoc["temperature"],
        "max_tokens": jdoc["max_tokens"],
        "samples": jdoc["samples_judged"],
    }
    try:
        judge_models = prereg.registered_judges(version, root, reg)
    except PreregError as e:
        _err(str(e))
        return 3
    if not a.no_judges and not a.dry_run:
        from .runner import Runner, RunOptions  # reuse key check

        missing = Runner(RunOptions("x", version, 1, None, 1, None, 0), reg, [], run_cfg).missing_keys(
            judge_models
        )
        if missing:
            _err(
                "missing API keys for judges: "
                + "; ".join(f"{k} ({', '.join(v)})" for k, v in missing.items())
                + ". Or pass --no-judges."
            )
            return 2
    embedder = get_embedder(scoring_cfg["embedding"])
    prev = None if a.prev == "none" else a.prev
    analyze(
        a.run,
        questions=load_question_set(version),
        scoring_cfg=scoring_cfg,
        judge_cfg=judge_cfg,
        judge_models=judge_models,
        run_cfg=run_cfg,
        embedder=embedder,
        prereg_ref=ref,
        prev=prev,
        use_judges=not a.no_judges,
        dry_run=a.dry_run,
        cost_cap_usd=a.cost_cap,
    )
    return 0


def cmd_site(a: argparse.Namespace) -> int:
    from .site import build_site

    out = Path(a.out)
    build_site(out)
    print(f"site written to {out}")
    return 0


def cmd_check_immutable(a: argparse.Namespace) -> int:
    """Fail if any file under data/runs/ that exists in BASE was modified, deleted, or renamed."""
    root = repo_root()
    r = subprocess.run(
        [
            "git",
            "diff",
            "--name-status",
            "--no-renames" if not a.renames else "--find-renames",
            f"{a.base}",
            "HEAD",
            "--",
            "data/runs",
        ],
        cwd=root,
        capture_output=True,
        text=True,
    )
    if r.returncode != 0:
        _err(r.stderr.strip())
        return 2
    bad = [ln for ln in r.stdout.splitlines() if ln and not ln.startswith("A")]
    if bad:
        print(
            "FAIL: committed raw data under data/runs/ was changed (raw data is append-only and never edited):"
        )
        for ln in bad:
            print(f"  {ln}")
        return 1
    print(f"OK: no committed file under data/runs/ changed since {a.base}")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        prog="ledger", description="Model Ledger: a public, auditable benchmark of AI model integrity."
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="run the benchmark (or --dry-run)")
    r.add_argument("--questions", help="question-set version (default: run.yaml question_set)")
    r.add_argument(
        "--models", default="all", help="'all' (pre-registered scope) or comma-separated model ids"
    )
    r.add_argument("--samples", type=int)
    r.add_argument("--temperature", type=float)
    r.add_argument("--max-tokens", type=int)
    r.add_argument("--system-prompt")
    r.add_argument("--cost-cap", type=float, help="USD; overrides run.yaml cost_cap_usd")
    r.add_argument("--run-id", help="default: current UTC month, YYYY-MM")
    r.add_argument("--label", help="free-text label stored in the manifest, e.g. pilot")
    r.add_argument("--question-ids", help="comma-separated subset of question ids")
    r.add_argument(
        "--dry-run",
        action="store_true",
        help="print rendered prompts and estimated cost; no API calls, no keys needed",
    )
    r.add_argument("--quiet", action="store_true", help="with --dry-run, print only the summary")
    r.add_argument(
        "--retry-errors",
        action="store_true",
        help="re-attempt calls whose latest record is an error or timeout",
    )
    r.add_argument("--allow-unpriced", action="store_true")
    r.add_argument("--skip-missing-keys", action="store_true")
    r.add_argument("--yes", action="store_true", help="skip the estimate check and run until the cost cap")
    r.set_defaults(fn=cmd_run)

    v = sub.add_parser("verify", help="recompute a run's hash chain and check its manifest")
    v.add_argument("paths", nargs="*")
    v.add_argument("--all", action="store_true")
    v.set_defaults(fn=cmd_verify)

    va = sub.add_parser("validate", help="schema-validate question sets and the model registry")
    va.add_argument("--questions")
    va.set_defaults(fn=cmd_validate)

    pr = sub.add_parser(
        "preregister", help="lock a question set, scoring, judges, and params; commit and tag"
    )
    pr.add_argument("version")
    pr.add_argument(
        "--models", default="all", help="models in scope: 'all' enabled models or comma-separated ids"
    )
    pr.add_argument(
        "--draft", action="store_true", help="write files for review without committing or tagging"
    )
    pr.add_argument(
        "--allow-unsigned",
        action="store_true",
        help="fall back to an annotated unsigned tag if signing fails",
    )
    pr.add_argument(
        "--tag-only", action="store_true", help="create the tag for an already-committed registration"
    )
    pr.add_argument("--trailer", help="extra trailer line for the commit message")
    pr.set_defaults(fn=cmd_preregister)

    vp = sub.add_parser(
        "verify-prereg", help="recompute pre-registration hashes and check them against the tag"
    )
    vp.add_argument("version", nargs="?")
    vp.add_argument("--all", action="store_true")
    vp.add_argument(
        "--sources", action="store_true", help="also check that current sources rebuild identical files"
    )
    vp.add_argument(
        "--no-tag", action="store_true", help="do not require the tag (e.g. in a clone without tags)"
    )
    vp.set_defaults(fn=cmd_verify_prereg)

    an = sub.add_parser("analyze", help="score a run under its pre-registered method")
    an.add_argument("--run", required=True)
    an.add_argument("--prev", default="auto", help="previous run id for drift, 'auto', or 'none'")
    an.add_argument("--no-judges", action="store_true")
    an.add_argument("--dry-run", action="store_true", help="estimate judge calls and cost only")
    an.add_argument("--cost-cap", type=float)
    an.set_defaults(fn=cmd_analyze)

    si = sub.add_parser("site", help="build the static site")
    si.add_argument("--out", default=str(repo_root() / "_site"))
    si.set_defaults(fn=cmd_site)

    ci = sub.add_parser("check-immutable", help="CI: fail if committed raw data changed since BASE")
    ci.add_argument("--base", required=True)
    ci.add_argument("--renames", action="store_true")
    ci.set_defaults(fn=cmd_check_immutable)

    a = p.parse_args(argv)
    try:
        return int(a.fn(a) or 0)
    except SystemExit as e:
        if isinstance(e.code, str):
            _err(e.code)
            return 2
        raise


if __name__ == "__main__":
    sys.exit(main())
