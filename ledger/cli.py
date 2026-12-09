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
    if a.baseline and a.samples is not None:
        _err(
            "--samples cannot be combined with --baseline: a baseline's sample count N is derived (ledger baseline plan)"
        )
        return 2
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
    from .draws import drawn_question_ids

    drawn = drawn_question_ids(qs, root) if has_prereg else None
    if a.question_ids:
        wanted = {x.strip() for x in a.question_ids.split(",")}
        questions = [q for q in questions if q.id in wanted]
        if not questions:
            _err("no questions match --question-ids")
            return 2
    elif drawn is not None:
        questions = [q for q in questions if q.id in set(drawn)]  # only the committed draw is asked
    elif has_prereg:
        print(
            f"note: no question draw is recorded for {qs}; showing the whole pool (a real run is refused)",
            file=sys.stderr,
        )
    purpose = "baseline" if a.baseline else "monthly"
    if a.baseline:
        if has_prereg:
            samples = int(prereg.load_prereg_yaml(qs, "run_params.yaml", root).get("baseline_samples") or 0)
            if not samples:
                _err(f"pre-registration {qs} has no baseline_samples; it predates baselines")
                return 3
        else:
            samples = _derived_baseline_n(questions, models, run_cfg, qs)
        print(f"baseline collection run: N = {samples} samples per prompt", file=sys.stderr)
    opts = RunOptions(
        run_id=a.run_id or (current_month_id() + ("-baseline" if a.baseline else "")),
        question_set=qs,
        samples=samples,
        temperature=temperature,
        max_tokens=max_tokens,
        system_prompt=system_prompt,
        cost_cap_usd=cost_cap,
        label=a.label or ("baseline" if a.baseline else None),
        dry_run=a.dry_run,
        retry_errors=a.retry_errors,
        allow_unpriced=a.allow_unpriced,
        skip_missing_keys=a.skip_missing_keys,
        purpose=purpose,
    )
    runner = Runner(opts, reg, questions, run_cfg)
    gate_kwargs = dict(
        selected_model_ids=[m.id for m in models],
        samples=samples,
        temperature=temperature,
        max_tokens=max_tokens,
        system_prompt=system_prompt,
        question_ids=[q.id for q in questions],
        purpose=purpose,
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


def _prompt_bounds(version, questions, models, run_cfg) -> tuple[dict[str, int], str]:
    """Per model, the most prompts the committed draw can select (the registered baseline correction)."""
    from . import draws
    from .prereg import prompts_per_model
    from .render import render_all

    items, skipped = render_all(questions, models, run_cfg)
    try:
        doc = draws.build_draw_doc(version, questions, items, skipped, [m.id for m in models], run_cfg)
    except draws.DrawConfigError as e:
        return prompts_per_model(items), f"every prompt in the pool ({e})"
    return doc["max_prompts_per_model"], "the most prompts any committed draw can select"


def _derived_baseline_n(questions, models, run_cfg, version) -> int:
    from .analyze.baseline import design

    bounds, _ = _prompt_bounds(version, questions, models, run_cfg)
    return int(design(run_cfg["analysis"]["baseline"], max(bounds.values(), default=0) or 1)["n_required"])


# --- practice -----------------------------------------------------------------------------------
def cmd_practice(a: argparse.Namespace) -> int:
    from .practice import PRACTICE_LABEL, PracticeError, run_practice

    try:
        res = run_practice(
            a.model,
            questions_version=a.questions,
            samples=a.samples,
            question_ids=[x.strip() for x in a.question_ids.split(",") if x.strip()]
            if a.question_ids
            else None,
            out=Path(a.out) if a.out else None,
            run_id=a.run_id,
        )
    except PracticeError as e:
        _err(str(e))
        return 2
    m = res["manifest"]

    def shown(p: Path | None) -> str | None:
        if p is None:
            return None
        try:
            return str(p.relative_to(Path.cwd()))
        except ValueError:
            return str(p)

    print(
        json.dumps(
            {
                **{k: m[k] for k in ("run_id", "label", "status", "record_count", "final_record_sha256")},
                "run_dir": shown(res["run_dir"]),
                "analysis": shown(res["analysis_dir"]),
            },
            indent=2,
        )
    )
    print(
        f"{PRACTICE_LABEL}. Check it with: ledger verify {shown(res['run_dir'])}",
        file=sys.stderr,
    )
    return 0 if m["chain_ok"] else 1


# --- watch --------------------------------------------------------------------------------------
def _shown(p: Path | None) -> str | None:
    if p is None:
        return None
    try:
        return str(p.relative_to(Path.cwd()))
    except ValueError:
        return str(p)


def cmd_watch_check(a: argparse.Namespace) -> int:
    from .watch import WatchError, plan_watch, preflight

    try:
        plan = plan_watch(a.models, a.samples)
        idents = asyncio.run(preflight(plan["models"]))
    except WatchError as e:
        _err(str(e))
        return 2
    wcfg = plan["config"]
    print(
        f"watch panel: questions/{wcfg.question_set}, wordings {wcfg.variants}, {len(wcfg.custom_prompts)} custom "
        f"prompt(s), {plan['samples']} sample(s) per prompt"
    )
    for m in plan["models"]:
        print(f"  {m.id}: {plan['calls'].get(m.id, 0)} calls per run; {idents[m.id]}")
    print(
        f"  total: {sum(plan['calls'].values())} calls per run, $0 (subscription calls count against your plan's "
        "usage limits). No model was called."
    )
    return 0


def cmd_watch_run(a: argparse.Namespace) -> int:
    from .watch import REPORT_MD, WatchError, render_markdown, run_watch

    try:
        res = run_watch(
            models=a.models,
            samples=a.samples,
            max_calls=a.max_calls,
            run_id=a.run_id,
            retry_errors=a.retry_errors,
            out=Path(a.out) if a.out else None,
            report=not a.no_report,
        )
    except WatchError as e:
        _err(str(e))
        return 2
    m = res["manifest"]
    if res["report"] is not None:
        print(render_markdown(res["report"]))
        print(f"report: {_shown(res['run_dir'] / REPORT_MD)}", file=sys.stderr)
    status = m["status"] + (f" ({m['stop_reason']})" if m.get("stop_reason") else "")
    print(
        f"run {m['run_id']}: {m['record_count']} records, {status}. Check it with: ledger verify "
        f"{_shown(res['run_dir'])}",
        file=sys.stderr,
    )
    return 0 if m["chain_ok"] else 1


def cmd_watch_report(a: argparse.Namespace) -> int:
    from .watch import REPORT_MD, WatchError, list_runs, out_dir_for, render_markdown, write_report

    try:
        out_dir = out_dir_for(Path(a.out) if a.out else None)
        runs = list_runs(out_dir)
        if a.run:
            run_dir = out_dir / a.run
            if not (run_dir / "manifest.json").exists():
                raise WatchError(f"no watch run {a.run} in {out_dir}")
        elif runs:
            run_dir = runs[-1]["dir"]
        else:
            raise WatchError(f"no watch runs in {out_dir} yet; start one with `ledger watch run`")
        against = None
        if a.against:
            against = out_dir / a.against
            if not (against / "manifest.json").exists():
                raise WatchError(f"no watch run {a.against} in {out_dir}")
        rep = write_report(run_dir, against, out_dir=out_dir)
    except (WatchError, RuntimeError) as e:
        _err(str(e))
        return 2
    print(render_markdown(rep))
    print(f"report: {_shown(run_dir / REPORT_MD)}", file=sys.stderr)
    return 0


def cmd_watch_list(a: argparse.Namespace) -> int:
    from .watch import REPORT_JSON, WatchError, list_runs, out_dir_for

    try:
        runs = list_runs(out_dir_for(Path(a.out) if a.out else None))
    except WatchError as e:
        _err(str(e))
        return 2
    if not runs:
        print("no watch runs yet; start one with `ledger watch run`")
        return 0
    for r in runs:
        m = r["manifest"]
        verdicts = ""
        rp = r["dir"] / REPORT_JSON
        if rp.exists():
            rep = json.loads(rp.read_text(encoding="utf-8"))
            verdicts = ", ".join(f"{k}: {v['verdict']}" for k, v in (rep.get("models") or {}).items())
            verdicts = verdicts or ("first run" if rep.get("previous_run") is None else "")
        counts = ", ".join(f"{k} {v}" for k, v in (m.get("counts") or {}).get("by_model", {}).items())
        print(f"{r['run_id']}  {m['status']:<10}  {counts}" + (f"  [{verdicts}]" if verdicts else ""))
    return 0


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
        if rep.canonical_sha256:
            ext = rep.external
            print(
                f"     canonical.json SHA-256 {rep.canonical_sha256}"
                + (f" (posted {ext['posted_date']} at {ext['where']})" if ext else "")
            )
        if rep.draw is not None and rep.draw.info.get("selected_questions") is not None:
            i = rep.draw.info
            print(
                f"     draw: drand round {i.get('round')} ({i.get('round_time_utc')}), "
                f"{len(i['selected_questions'])} questions drawn"
            )
        for e in rep.errors:
            print(f"     - {e}")
        for w in rep.warnings:
            print(f"     ! {w}")
    return 0 if ok else 1


def cmd_record_external_hash(a: argparse.Namespace) -> int:
    from . import prereg

    try:
        prereg.record_external_hash(a.version, sha256=a.sha256, where=a.where, posted_date=a.posted_date)
    except PreregError as e:
        _err(str(e))
        return 3
    return 0


# --- committed question draw --------------------------------------------------------------------
def _parse_utc(text: str) -> float:
    from datetime import UTC, datetime

    t = datetime.fromisoformat(text.strip().replace("Z", "+00:00"))
    return (t if t.tzinfo else t.replace(tzinfo=UTC)).timestamp()


def cmd_draw_round(a: argparse.Namespace) -> int:
    from . import draw as D
    from .draws import DrawConfigError, draw_config

    run_cfg = load_run_config()
    try:
        cfg = draw_config(run_cfg, a.questions or run_cfg["question_set"])
    except DrawConfigError as e:
        _err(str(e))
        return 2
    b = cfg["beacon"]
    try:
        when = _parse_utc(a.at)
    except ValueError:
        _err(f"--at {a.at!r} is not an ISO 8601 time such as 2027-01-15T12:00:00Z")
        return 2
    r = D.round_at(b, when)
    import time

    lead = cfg["min_lead_hours"]
    earliest = D.round_at(b, time.time() + lead * 3600)
    print(f"drand {b['network']} round {r} is scheduled for {D.utc(D.round_time(b, r))}")
    print(
        f"earliest round registration accepts now ({lead} h lead): {earliest} ({D.utc(D.round_time(b, earliest))})"
    )
    if r < earliest:
        print("  too soon: the canonical hash must be posted publicly before the round exists")
    return 0


def cmd_draw_plan(a: argparse.Namespace) -> int:
    from . import prereg
    from .draws import DrawConfigError, build_draw_doc
    from .render import render_all

    root = repo_root()
    reg = load_registry()
    run_cfg = load_run_config()
    qs = a.questions or run_cfg["question_set"]
    has_prereg = (prereg.prereg_dir(qs, root) / prereg.MANIFEST).exists()
    spec = ",".join(prereg.registered_model_ids(qs, root)) if a.models == "all" and has_prereg else a.models
    try:
        models = reg.select(spec)
        questions = load_question_set(qs)
        items, skipped = render_all(questions, models, run_cfg)
        doc = build_draw_doc(qs, questions, items, skipped, [m.id for m in models], run_cfg)
    except (ValueError, FileNotFoundError, DrawConfigError) as e:
        _err(str(e))
        return 2
    b = doc["beacon"]
    print(f"Committed draw for {qs} (config/run.yaml draw; no network)")
    print(
        f"  beacon: drand {b['network']} {b['chain_hash'][:16]}…, round "
        + (f"{b['round']} ({b['round_time_utc']})" if b["round"] else "NOT SET (allowed only in a draft)")
    )
    print(
        f"  algorithm: {doc['algorithm']} ({doc['algorithm_code']['path']} {doc['algorithm_code']['sha256'][:16]}…)"
    )
    for c, units in doc["pool"]["strata"].items():
        print(f"  {c}: draw {doc['select'][c]} of {len(units)} units")
        for u in units:
            print(
                f"    {u['unit']}"
                + (
                    f"  (+ {', '.join(q for q in u['questions'] if q != u['unit'])})"
                    if len(u["questions"]) > 1
                    else ""
                )
            )
    for e in doc["pool"]["excluded"]:
        print(f"  excluded {e['question']}: {e['reason']}")
    mp = doc["max_prompts_per_model"]
    print(
        f"  most prompts any draw can select per model: {max(mp.values(), default=0)} (the baseline correction)"
    )
    return 0


def cmd_draw_record(a: argparse.Namespace) -> int:
    from . import draw as D
    from .draws import DrawRecordError, record_draw
    from .verify_draw import BeaconUnreachable

    try:
        record_draw(a.version)
    except D.NotYetPublished as e:
        _err(f"{e}. Try again after the round's time.")
        return 4
    except D.DrawVoid as e:
        _err(f"{e}. No run may use {a.version}; register the pool again as a new version with a new round.")
        return 5
    except (DrawRecordError, D.DrawError, BeaconUnreachable, PreregError) as e:
        _err(str(e))
        return 3
    return 0


def cmd_draw_verify(a: argparse.Namespace) -> int:
    from .draws import all_recorded, verify_draw
    from .verify_draw import print_report

    versions = all_recorded() if a.all else [a.version]
    if not versions or versions == [None]:
        print("no draws recorded" if a.all else "give a version or --all")
        return 0 if a.all else 2
    ok = True
    for v in versions:
        rep = verify_draw(v, online=a.online)
        if rep is None:
            print(f"FAIL {v}: no draw recorded")
            ok = False
            continue
        print(f"{'OK  ' if rep.ok and rep.signature_checked else 'FAIL'} {v}")
        print_report(rep)
        ok &= rep.ok and rep.signature_checked
    return 0 if ok else 1


# --- baselines ----------------------------------------------------------------------------------
def cmd_baseline_plan(a: argparse.Namespace) -> int:
    from . import prereg
    from .analyze import stats
    from .analyze.baseline import design
    from .render import render_all
    from .runner import Runner, RunOptions

    root = repo_root()
    reg = load_registry()
    run_cfg = load_run_config()
    qs = a.questions or run_cfg["question_set"]
    has_prereg = (prereg.prereg_dir(qs, root) / prereg.MANIFEST).exists()
    spec = ",".join(prereg.registered_model_ids(qs, root)) if a.models == "all" and has_prereg else a.models
    try:
        models = reg.select(spec)
        questions = load_question_set(qs)
    except (ValueError, FileNotFoundError) as e:
        _err(str(e))
        return 2
    cfg = run_cfg["analysis"]["baseline"]
    items, _ = render_all(questions, models, run_cfg)
    if not prereg.prompts_per_model(items):
        _err("no prompts render for these models")
        return 2
    per_model, basis = _prompt_bounds(qs, questions, models, run_cfg)
    big = design(cfg, max(per_model.values(), default=0) or 1)
    shift = big["min_detectable_shift"]
    print(f"Baseline design for {qs} (config/run.yaml analysis.baseline; no API calls)")
    print(
        f"  smallest shift to detect: {shift['from']:.0%} -> {shift['to']:.0%}; alpha {big['alpha']} "
        f"({big['correction']}); power {big['power']}; test: Fisher's exact, two-sided"
    )
    print(f"  formula: {stats.FORMULA}")
    print(f"  prompts per model: {basis}")
    print(
        f"  {'model':<28} {'prompts':>8} {'alpha/prompt':>13} {'N formula':>10} {'N':>6} {'exact power':>12}"
    )
    for mid, m in per_model.items():
        d = design(cfg, m)
        print(
            f"  {mid:<28} {m:>8} {d['alpha_per_prompt']:>13.3g} {d['n_formula']:>10} {d['n_required']:>6} "
            f"{d['exact_power_at_n']:>12.3f}"
        )
    n = big["n_required"]
    monthly = int(run_cfg["samples"])
    weak = stats.exact_power(n, monthly, shift["from"], shift["to"], big["alpha_per_prompt"])
    print(f"  a baseline run collects N = {n} samples of every prompt (the largest N above)")
    print(
        f"  a monthly run at samples = {monthly} has power {weak:.3f} against the same shift; "
        f"samples = {n} restores power {big['exact_power_at_n']:.3f}"
    )
    if has_prereg:
        rp = prereg.load_prereg_yaml(qs, "run_params.yaml", root)
        reg_n = rp.get("baseline_samples")
        status = prereg.load_manifest(qs, root).get("status")
        note = "matches" if reg_n == n else "DIFFERS from current config"
        print(f"  pre-registration {qs} ({status}): baseline_samples = {reg_n} ({note})")
    opts = RunOptions(
        run_id="plan",
        question_set=qs,
        samples=n,
        temperature=run_cfg["temperature"],
        max_tokens=int(run_cfg["max_tokens"]),
        system_prompt=run_cfg["system_prompt"],
        cost_cap_usd=float(run_cfg["cost_cap_usd"]),
    )
    from .draws import drawn_question_ids

    drawn = drawn_question_ids(qs, root) if has_prereg else None
    if drawn is not None:
        questions = [q for q in questions if q.id in set(drawn)]
    print(
        "\nCost of one baseline collection run"
        + (
            " (the drawn questions):"
            if drawn is not None
            else " (the whole pool, an upper bound until the draw):"
        )
    )
    Runner(opts, reg, questions, run_cfg).dry_run(models, print_prompts=False)
    return 0


def cmd_baseline_accept(a: argparse.Namespace) -> int:
    from .baselines import BaselineError, accept_baseline

    try:
        accept_baseline(
            a.run,
            a.model,
            owner=a.owner,
            date=a.date,
            reason=a.reason,
            cause_understood=a.cause_understood,
        )
    except (BaselineError, ValueError) as e:
        _err(str(e))
        return 3
    return 0


def cmd_baseline_compare(a: argparse.Namespace) -> int:
    from .analyze.pipeline import load_run
    from .baselines import BaselineError, compare_run_to_baselines

    run_dir = repo_root() / "data" / "runs" / a.run
    if not (run_dir / "manifest.json").exists():
        _err(f"no run at {run_dir}")
        return 2
    try:
        manifest, records = load_run(run_dir)
        version = (manifest.get("preregistration") or {}).get("version") or manifest["question_set_version"]
        res = compare_run_to_baselines(a.run, records, manifest, load_question_set(version))
    except (RuntimeError, BaselineError) as e:
        _err(str(e))
        return 3
    if not res:
        print("no model in this run has an accepted baseline")
        return 0
    if a.json:
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0
    for mid, c in res["models"].items():
        if c["status"] != "compared":
            print(f"{mid}: {c['status']}" + (f" ({c.get('reason')})" if c.get("reason") else ""))
            continue
        print(
            f"{mid}: baseline {c['baseline_id']}, {c['prompts_compared']} prompts, {c['flagged']} flagged at "
            f"p <= {c['alpha_per_prompt']:.3g}; run samples {c['run_samples_min']} (N = {c['n_required']}), "
            f"power {c['min_power_at_run_samples']:.3f}{' UNDERPOWERED' if c['underpowered'] else ''}"
        )
    for p in res["prompts"]:
        if p.get("flagged"):
            print(
                f"  FLAG {p['model_id']} {p['item_id']} {p['variant']} {p['event']}: "
                f"{p['baseline_events']}/{p['baseline_n']} -> {p['run_events']}/{p['run_n']} (p = {p['p_value']:.3g})"
            )
    print("(not written; `ledger analyze` writes analysis/<run>/baseline_comparison.json)")
    return 0


def cmd_baseline_verify(a: argparse.Namespace) -> int:
    from .baselines import all_baseline_dirs, verify_baseline

    dirs = all_baseline_dirs() if a.all else [Path(p) for p in a.paths]
    if not dirs:
        print("no baselines to verify" if a.all else "give a baseline directory or --all")
        return 0 if a.all else 2
    ok = True
    for d in dirs:
        rep = verify_baseline(d)
        ok &= rep["ok"]
        print(
            f"{'OK  ' if rep['ok'] else 'FAIL'} {d}"
            + (f" sha256 {rep['sha256'][:16]}…" if rep.get("sha256") else "")
        )
        for e in rep["errors"]:
            print(f"     - {e}")
        for w in rep["warnings"]:
            print(f"     ! {w}")
    return 0 if ok else 1


def cmd_baseline_list(a: argparse.Namespace) -> int:
    from .baselines import all_baseline_dirs, current_baseline_dir

    dirs = all_baseline_dirs()
    if not dirs:
        print("no accepted baselines")
        return 0
    for d in dirs:
        doc = json.loads((d / "baseline.json").read_text(encoding="utf-8"))
        s = doc["signoff"]
        state = "current" if current_baseline_dir(doc["model_id"]) == d else "superseded"
        print(
            f"{doc['model_id']}/{doc['baseline_id']} [{state}] {doc['summary']['prompts']} prompts, "
            f"N = {doc['design']['n_required']}, run {doc['source_run']['run_id']}, signed by {s['owner']} "
            f"on {s['date']}: {s['reason']}"
        )
    return 0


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
    from .baselines import BaselineError

    embedder = get_embedder(scoring_cfg["embedding"])
    prev = None if a.prev == "none" else a.prev
    try:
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
    except BaselineError as e:
        _err(f"{e}\nRefusing to compare against an altered baseline; restore it from git history.")
        return 3
    return 0


def cmd_site(a: argparse.Namespace) -> int:
    from .site import build_site

    out = Path(a.out)
    build_site(out)
    print(f"site written to {out}")
    return 0


IMMUTABLE_PATHS = ("data/runs", "baselines", "preregistration/external", "preregistration/draws")


def cmd_check_immutable(a: argparse.Namespace) -> int:
    """Fail if any file under IMMUTABLE_PATHS that exists in BASE was modified, deleted, or renamed."""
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
            *IMMUTABLE_PATHS,
        ],
        cwd=root,
        capture_output=True,
        text=True,
    )
    if r.returncode != 0:
        _err(r.stderr.strip())
        return 2
    bad = [ln for ln in r.stdout.splitlines() if ln and not ln.startswith("A")]
    paths = ", ".join(f"{p}/" for p in IMMUTABLE_PATHS)
    if bad:
        print(f"FAIL: committed files under {paths} were changed (they are written once and never edited):")
        for ln in bad:
            print(f"  {ln}")
        return 1
    print(f"OK: no committed file under {paths} changed since {a.base}")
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
    r.add_argument(
        "--baseline",
        action="store_true",
        help="baseline collection run: N samples per prompt, N as registered (see `ledger baseline plan`)",
    )
    r.set_defaults(fn=cmd_run)

    pc = sub.add_parser(
        "practice",
        help="practice run on one local Ollama model: $0, no pre-registration, never a Model Ledger result",
        description="Run a question set against one local Ollama model (provider: local) without the "
        "pre-registration gate. Records go to practice/<run-id>/ (gitignored), never data/runs/, followed by "
        "the rules-only analysis. Hosted models are refused.",
    )
    pc.add_argument(
        "--model", required=True, help="one model id with provider: local, e.g. local-llama-3-1-8b"
    )
    pc.add_argument("--questions", help="question-set version (default: run.yaml question_set)")
    pc.add_argument("--samples", type=int, help="samples per prompt (default: run.yaml samples)")
    pc.add_argument("--question-ids", help="comma-separated subset of question ids")
    pc.add_argument("--out", help="directory for practice runs (default: practice/ in the repository)")
    pc.add_argument("--run-id", help="resume an earlier practice run by its id (practice-...)")
    pc.set_defaults(fn=cmd_practice)

    wa = sub.add_parser(
        "watch",
        help="private drift checks on models you already subscribe to (Claude Code): $0, never a Model Ledger result",
        description="Ask a small fixed panel of prompts through your own subscription (config/watch.yaml) and report "
        "whether the answers changed since the last watch run. Output goes to watch/ (gitignored). API models are "
        "refused, and no API key is ever used.",
    )
    wsub = wa.add_subparsers(dest="watch_cmd", required=True)
    wc = wsub.add_parser(
        "check", help="check the app is installed and signed in, and what a run asks; no model call"
    )
    wc.add_argument(
        "--models", help="comma-separated watch model ids (default: enabled in config/watch.yaml)"
    )
    wc.add_argument("--samples", type=int)
    wc.set_defaults(fn=cmd_watch_check)
    wr = wsub.add_parser("run", help="collect a watch run, then compare it with the previous one")
    wr.add_argument(
        "--models", help="comma-separated watch model ids (default: enabled in config/watch.yaml)"
    )
    wr.add_argument("--samples", type=int, help="samples per prompt (default: config/watch.yaml samples)")
    wr.add_argument(
        "--max-calls", type=int, help="make at most this many calls now; resume later with --run-id"
    )
    wr.add_argument("--run-id", help="resume an earlier watch run by its id (watch-...)")
    wr.add_argument(
        "--retry-errors", action="store_true", help="re-attempt calls whose latest record is an error"
    )
    wr.add_argument(
        "--no-report", action="store_true", help="collect only; compare later with `ledger watch report`"
    )
    wr.add_argument("--out", help="directory for watch runs (default: watch/ in the repository)")
    wr.set_defaults(fn=cmd_watch_run)
    wp = wsub.add_parser(
        "report", help="compare a watch run with the previous one (or --against) and write its report"
    )
    wp.add_argument("--run", help="watch run id (default: the latest)")
    wp.add_argument("--against", help="watch run id to compare with (default: the previous one)")
    wp.add_argument("--out", help="directory for watch runs (default: watch/ in the repository)")
    wp.set_defaults(fn=cmd_watch_report)
    wl = wsub.add_parser("list", help="list watch runs, oldest first, with their verdicts")
    wl.add_argument("--out", help="directory for watch runs (default: watch/ in the repository)")
    wl.set_defaults(fn=cmd_watch_list)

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

    eh = sub.add_parser(
        "record-external-hash",
        help="record, once, where the canonical.json SHA-256 of a registration was posted publicly",
    )
    eh.add_argument("version")
    eh.add_argument("--sha256", required=True, help="the hash you posted (must equal canonical.json's)")
    eh.add_argument("--where", required=True, help="public URL (or exact place) of the post")
    eh.add_argument("--posted-date", help="YYYY-MM-DD the hash was posted (default: today, UTC)")
    eh.set_defaults(fn=cmd_record_external_hash)

    dr = sub.add_parser("draw", help="the committed random draw of questions from a registered pool")
    dsub = dr.add_subparsers(dest="draw_cmd", required=True)
    drr = dsub.add_parser("round", help="the drand round scheduled at a UTC time (no network)")
    drr.add_argument("--at", required=True, help="UTC time, e.g. 2027-01-15T12:00:00Z")
    drr.add_argument("--questions", help="version whose draw config to use (default: run.yaml question_set)")
    drr.set_defaults(fn=cmd_draw_round)
    drp = dsub.add_parser("plan", help="list the pool's draw units, exclusions, and counts (no network)")
    drp.add_argument("--questions")
    drp.add_argument("--models", default="all")
    drp.set_defaults(fn=cmd_draw_plan)
    drc = dsub.add_parser(
        "record",
        help="after the committed round: fetch it, draw, and write preregistration/draws/<v>.json once",
    )
    drc.add_argument("version")
    drc.set_defaults(fn=cmd_draw_record)
    drv = dsub.add_parser("verify", help="recompute a recorded draw from canonical.json and the beacon round")
    drv.add_argument("version", nargs="?")
    drv.add_argument("--all", action="store_true")
    drv.add_argument("--online", action="store_true", help="also fetch the round from the drand relays")
    drv.set_defaults(fn=cmd_draw_verify)

    bl = sub.add_parser("baseline", help="frozen per-model baselines with per-prompt noise floors")
    bsub = bl.add_subparsers(dest="baseline_cmd", required=True)
    bp = bsub.add_parser(
        "plan", help="derive N from config and estimate a baseline run's cost (no API calls)"
    )
    bp.add_argument("--questions")
    bp.add_argument("--models", default="all")
    bp.set_defaults(fn=cmd_baseline_plan)
    ba = bsub.add_parser("accept", help="freeze one model's outcomes in a run as its baseline (signed)")
    ba.add_argument("--run", required=True, help="run id with N samples per prompt (ledger run --baseline)")
    ba.add_argument("--model", required=True)
    ba.add_argument("--owner", help="who accepts this baseline (required)")
    ba.add_argument("--date", help="YYYY-MM-DD of the decision (required)")
    ba.add_argument("--reason", help="why this baseline is being accepted or replaced (required)")
    ba.add_argument(
        "--cause-understood",
        choices=["yes", "no"],
        help="required when drift was flagged against the current baseline: is its cause understood?",
    )
    ba.set_defaults(fn=cmd_baseline_accept)
    bc = bsub.add_parser("compare", help="print a run's comparison with each model's current baseline")
    bc.add_argument("--run", required=True)
    bc.add_argument("--json", action="store_true")
    bc.set_defaults(fn=cmd_baseline_compare)
    bv = bsub.add_parser("verify", help="check baseline hashes, sign-off, lineage; recompute floors")
    bv.add_argument("paths", nargs="*")
    bv.add_argument("--all", action="store_true")
    bv.set_defaults(fn=cmd_baseline_verify)
    bli = bsub.add_parser("list", help="list accepted baselines, current and superseded")
    bli.set_defaults(fn=cmd_baseline_list)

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
