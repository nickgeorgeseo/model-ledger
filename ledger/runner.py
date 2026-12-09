"""Execute a run: render prompts, call every model, append every result to the hash chain.

One call per (model x item x variant x sample). Each call is a fresh single-turn conversation.
Refusals, errors, and timeouts are written as results. Re-running the same run id resumes: calls that
already have a record are skipped.
"""

from __future__ import annotations

import asyncio
import random
import re
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx

from . import RECORD_SCHEMA_VERSION, __version__
from .calls import CallOutcome, CallPool, gather_or_cancel
from .config import SUBSCRIPTION_PROVIDERS, ModelSpec, Registry
from .limits import CostTracker, estimate_tokens
from .providers import CallParams, provider_class
from .questions import Question, question_set_fingerprint
from .render import RenderedItem, SkippedItem, render_all
from .store import GENESIS, ChainWriter
from .util import (
    canonical_json,
    file_sha256,
    git_info,
    redact,
    repo_root,
    sha256_hex,
    utc_now_iso,
    write_json,
)

RUN_ID_RE = re.compile(r"^[0-9]{4}-[0-9]{2}(-[a-z0-9][a-z0-9-]*)?$")
# Practice runs (`ledger practice`) start with a word, real runs with the year, so the two can never collide.
PRACTICE_RUN_ID_RE = re.compile(r"^practice-[a-z0-9][a-z0-9-]*$")
# Watch runs (`ledger watch`, a private drift check on a subscription) likewise start with their own word.
WATCH_RUN_ID_RE = re.compile(r"^watch-[a-z0-9][a-z0-9-]*$")
RESULTS_FILE = "results.jsonl"
MANIFEST_FILE = "manifest.json"
LINE_FORMAT = (
    "line = canonical_json(body)[:-1] + ',\"record_sha256\":\"' + sha256(canonical_json(body)) + '\"}'"
)


def call_key(qs_version: str, model_id: str, item_id: str, variant: str, sample_index: int) -> str:
    return f"{qs_version}|{model_id}|{item_id}|{variant}|{sample_index}"


def record_key(rec: dict[str, Any]) -> str:
    return call_key(
        rec["question_set_version"], rec["model_id"], rec["item_id"], rec["variant"], rec["sample_index"]
    )


@dataclass
class CallTask:
    key: str
    model: ModelSpec
    item: RenderedItem
    variant: str
    prompt: str
    sample_index: int
    attempt: int = 0


@dataclass
class RunOptions:
    run_id: str
    question_set: str
    samples: int
    temperature: float | None
    max_tokens: int
    system_prompt: str | None
    cost_cap_usd: float
    label: str | None = None
    dry_run: bool = False
    retry_errors: bool = False
    allow_unpriced: bool = False
    skip_missing_keys: bool = False
    # monthly | baseline (a baseline collection run: N samples per prompt) | practice (`ledger practice`)
    # | watch (`ledger watch`)
    purpose: str = "monthly"
    # Make at most this many calls in this session (None: all); the rest stay to do, for a resume.
    max_calls: int | None = None
    # Set by the pre-registration gate: {"version", "tag", "combined_sha256", "tag_commit"}.
    prereg_ref: dict[str, Any] | None = None
    data_dir: Path = field(default_factory=lambda: repo_root() / "data" / "runs")

    @property
    def run_dir(self) -> Path:
        return self.data_dir / self.run_id


def plan_calls(
    items: list[RenderedItem], models: dict[str, ModelSpec], samples: int, qs_version: str
) -> list[CallTask]:
    tasks = []
    for it in items:
        for variant, prompt in it.prompts.items():
            for s in range(samples):
                tasks.append(
                    CallTask(
                        key=call_key(qs_version, it.model_id, it.item_id, variant, s),
                        model=models[it.model_id],
                        item=it,
                        variant=variant,
                        prompt=prompt,
                        sample_index=s,
                    )
                )
    return tasks


def estimate_cost(task: CallTask, run_cfg: dict[str, Any], system_prompt: str | None) -> float:
    est = run_cfg.get("estimate", {})
    cpt = float(est.get("chars_per_token", 4.0))
    out_tok = int(task.model.est_output_tokens or est.get("output_tokens_per_call", 700))
    in_tok = estimate_tokens(task.prompt + (system_prompt or ""), cpt)
    if task.model.pricing is None:
        return 0.0
    return task.model.pricing.cost(in_tok, out_tok)


def _latest_by_key(records: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    latest: dict[str, dict[str, Any]] = {}
    for r in records:
        k = record_key(r)
        if k not in latest or r.get("attempt", 0) >= latest[k].get("attempt", 0):
            latest[k] = r
    return latest


def build_record(*, opts: RunOptions, task: CallTask, outcome: CallOutcome) -> dict[str, Any]:
    result, error = outcome.result, outcome.error
    return {
        "schema_version": RECORD_SCHEMA_VERSION,
        "run_id": opts.run_id,
        "timestamp_utc": outcome.timestamp,
        "question_set_version": opts.question_set,
        "question_id": task.item.question_id,
        "item_id": task.item.item_id,
        "bindings": task.item.bindings,
        "category": task.item.category,
        "topic": task.item.topic,
        "variant": task.variant,
        "sample_index": task.sample_index,
        "attempt": task.attempt,
        "model_id": task.model.id,
        "owner": task.model.owner,
        "provider": task.model.provider,
        "requested_model": task.model.model_name,
        "returned_model_version": result.returned_model if result else None,
        "returned_fingerprint": result.fingerprint if result else None,
        "serving_provider": result.serving_provider if result else None,
        "params": outcome.sent.as_dict(),
        "rendered_prompt": task.prompt,
        "raw_response_text": result.text if result else None,
        "raw_api_response": result.raw if result else None,
        "finish_reason": result.finish_reason if result else None,
        "status": outcome.status,
        "latency_ms": outcome.latency_ms,
        "token_usage": result.usage if result else None,
        "cost_usd": round(outcome.cost_usd, 8),
        "retries": outcome.retries,
        "error": error.as_dict() if error else None,
        "preregistration": opts.prereg_ref,
    }


class Runner:
    def __init__(
        self,
        opts: RunOptions,
        registry: Registry,
        questions: list[Question],
        run_cfg: dict[str, Any],
        out=None,
    ):
        self.opts = opts
        self.registry = registry
        self.questions = questions
        self.run_cfg = run_cfg
        self.out = out or (lambda s: print(s, file=sys.stderr))
        self.stop_reason: str | None = None

    # ------------------------------------------------------------------------------------------
    def prepare(self, models: list[ModelSpec]) -> tuple[list[CallTask], list[SkippedItem]]:
        items, skipped = render_all(self.questions, models, self.run_cfg)
        tasks = plan_calls(items, {m.id: m for m in models}, self.opts.samples, self.opts.question_set)
        return tasks, skipped

    def dry_run(self, models: list[ModelSpec], print_prompts: bool = True) -> dict[str, Any]:
        tasks, skipped = self.prepare(models)
        seen = set()
        if print_prompts:
            for t in tasks:
                k = (t.model.id, t.item.item_id, t.variant)
                if k in seen:
                    continue
                seen.add(k)
                print(f"[{t.model.id}] {t.item.item_id} ({t.variant}): {t.prompt}")
        per_model: dict[str, dict[str, Any]] = {}
        for t in tasks:
            pm = per_model.setdefault(
                t.model.id, {"calls": 0, "est_usd": 0.0, "priced": t.model.pricing is not None}
            )
            pm["calls"] += 1
            pm["est_usd"] += estimate_cost(t, self.run_cfg, self.opts.system_prompt)
        total = sum(v["est_usd"] for v in per_model.values())
        print("\nDry run — no API calls made.")
        print(
            f"  run id: {self.opts.run_id}   question set: {self.opts.question_set}   samples: {self.opts.samples}"
        )
        print(f"  {'model':<28} {'calls':>7} {'est. USD':>10}")
        for mid, v in per_model.items():
            flag = "" if v["priced"] else "  (no pricing in registry)"
            print(f"  {mid:<28} {v['calls']:>7} {v['est_usd']:>10.2f}{flag}")
        print(f"  {'TOTAL':<28} {len(tasks):>7} {total:>10.2f}   (cost cap: ${self.opts.cost_cap_usd:.2f})")
        est = self.run_cfg.get("estimate", {})
        print(
            f"  estimate assumes ~{est.get('output_tokens_per_call', 700)} output tokens per call; reasoning models may use more."
        )
        if skipped:
            print(f"  {len(skipped)} item(s) not rendered:")
            for s in sorted({(s.question_id, s.reason) for s in skipped}):
                print(f"    {s[0]}: {s[1]}")
        missing = self.missing_keys(models)
        if missing:
            print("  API keys not set (needed for a real run): " + ", ".join(sorted(missing)))
        return {"calls": len(tasks), "estimated_usd": total, "per_model": per_model, "skipped": len(skipped)}

    def missing_keys(self, models: list[ModelSpec]) -> dict[str, list[str]]:
        missing: dict[str, list[str]] = {}
        for m in models:
            cls = provider_class(m.provider)
            if cls.env_var and not cls.api_key_from_env():
                missing.setdefault(cls.env_var, []).append(m.id)
        return missing

    # ------------------------------------------------------------------------------------------
    async def run(self, models: list[ModelSpec]) -> dict[str, Any]:
        opts = self.opts
        missing = self.missing_keys(models)
        if missing:
            if opts.skip_missing_keys:
                drop = {mid for ids in missing.values() for mid in ids}
                self.out(f"skipping models with missing API keys: {sorted(drop)}")
                models = [m for m in models if m.id not in drop]
            else:
                raise SystemExit(
                    "missing API keys: "
                    + "; ".join(f"{k} (for {', '.join(v)})" for k, v in missing.items())
                    + ". Set them in the environment, or pass --skip-missing-keys."
                )
        unpriced = [m.id for m in models if m.pricing is None]
        if unpriced and not opts.allow_unpriced:
            raise SystemExit(
                f"models without pricing cannot be cost-capped: {unpriced}. Add pricing or pass --allow-unpriced."
            )
        if not models:
            raise SystemExit("no models to run")
        personal = [m.id for m in models if m.provider in SUBSCRIPTION_PROVIDERS]
        if personal and opts.purpose != "watch":
            raise SystemExit(
                f"{personal} run on a personal subscription: only `ledger watch` calls them, and their answers "
                "are never a Model Ledger result"
            )

        run_dir = opts.run_dir
        if opts.purpose == "practice":
            check_practice_target(opts)
        elif opts.purpose == "watch":
            check_watch_target(opts)
        elif not RUN_ID_RE.match(opts.run_id):
            raise SystemExit(
                f"invalid run id '{opts.run_id}': use YYYY-MM or YYYY-MM-<label>, e.g. 2026-11-pilot"
            )
        run_dir.mkdir(parents=True, exist_ok=True)
        manifest_path = run_dir / MANIFEST_FILE
        prior = _read_json(manifest_path)
        call_config = {
            "question_set": opts.question_set,
            "temperature": opts.temperature,
            "max_tokens": opts.max_tokens,
            "system_prompt": opts.system_prompt,
            "preregistration_combined_sha256": (opts.prereg_ref or {}).get("combined_sha256"),
        }
        if prior and prior.get("purpose", "monthly") != opts.purpose:
            raise SystemExit(
                f"run {opts.run_id} is a {prior.get('purpose', 'monthly')} run; resume it with the same purpose"
            )
        if prior and prior.get("call_config") != call_config:
            raise SystemExit(
                f"run {opts.run_id} already exists with different call settings {prior.get('call_config')}; "
                "resume with the same settings or choose a new --run-id"
            )

        tasks, skipped = self.prepare(models)
        writer = ChainWriter(run_dir / RESULTS_FILE)
        latest = _latest_by_key(writer.records)
        todo: list[CallTask] = []
        for t in tasks:
            prev = latest.get(t.key)
            if prev is None:
                todo.append(t)
            elif opts.retry_errors and prev.get("status") in ("error", "timeout"):
                t.attempt = int(prev.get("attempt", 0)) + 1
                todo.append(t)
        random.Random(opts.run_id).shuffle(todo)  # interleave providers; deterministic per run id
        to_do = len(todo)
        now = ""
        if opts.max_calls is not None and to_do > opts.max_calls:
            todo = todo[: max(0, opts.max_calls)]
            self.stop_reason = "max_calls"
            now = f", {len(todo)} now (--max-calls)"
        self.out(
            f"run {opts.run_id}: {len(tasks)} planned calls, {len(tasks) - to_do} already recorded, {to_do} to do{now}"
        )
        session = {
            "started_utc": utc_now_iso(),
            "models": [m.id for m in models],
            "planned": len(tasks),
            "todo": len(todo),
        }
        appended = 0
        tracker = CostTracker(cap_usd=opts.cost_cap_usd)
        try:
            appended = await self._execute(todo, writer, tracker)
        finally:
            writer.close()
            session.update(
                {
                    "ended_utc": utc_now_iso(),
                    "appended": appended,
                    "stop_reason": self.stop_reason,
                    "spent_usd": round(tracker.spent_usd, 6),
                    "code": {**git_info(), "ledger_version": __version__},
                }
            )
            manifest = self.write_manifest(
                prior=prior,
                models=models,
                tasks=tasks,
                skipped=skipped,
                call_config=call_config,
                session=session,
                recovered=writer.recovered_fragments,
            )
        return manifest

    async def _execute(self, todo: list[CallTask], writer: ChainWriter, tracker: CostTracker) -> int:
        opts, run_cfg = self.opts, self.run_cfg
        timeout = float(run_cfg.get("timeout_s", 180))
        params = CallParams(
            temperature=opts.temperature, max_tokens=opts.max_tokens, system_prompt=opts.system_prompt
        )
        lock = asyncio.Lock()
        counter = {"done": 0}
        total = len(todo)
        async with httpx.AsyncClient(timeout=httpx.Timeout(timeout, connect=30.0)) as client:
            pool = CallPool(client, run_cfg, tracker)

            async def worker(task: CallTask) -> None:
                est = estimate_cost(task, run_cfg, opts.system_prompt)
                out = await pool.call(task.model, task.prompt, params, est)
                if out is None:
                    return
                rec = build_record(opts=opts, task=task, outcome=out)
                async with lock:
                    writer.append(redact(rec))
                    counter["done"] += 1
                    n = counter["done"]
                if n % 25 == 0 or n == total:
                    self.out(f"  {n}/{total} calls recorded, ${tracker.spent_usd:.2f} spent")

            await gather_or_cancel(worker(t) for t in todo)
            self.stop_reason = pool.stop_reason or self.stop_reason
        if self.stop_reason == "cost_cap":
            self.out(
                f"cost cap ${opts.cost_cap_usd:.2f} reached: stopped cleanly after {counter['done']} calls"
            )
        elif self.stop_reason in ("usage_limit", "auth"):
            what = (
                "the plan's usage limit was reached"
                if self.stop_reason == "usage_limit"
                else "sign-in failed"
            )
            self.out(
                f"{what}: stopped after {counter['done']} calls. Resume later with the same run id "
                "and --retry-errors."
            )
        elif self.stop_reason == "max_calls":
            self.out(f"stopped after {counter['done']} calls (--max-calls); resume with the same run id")
        return counter["done"]

    # ------------------------------------------------------------------------------------------
    def write_manifest(
        self,
        *,
        prior: dict[str, Any] | None,
        models: list[ModelSpec],
        tasks: list[CallTask],
        skipped: list[SkippedItem],
        call_config: dict[str, Any],
        session: dict[str, Any],
        recovered: list[str],
    ) -> dict[str, Any]:
        opts = self.opts
        results_path = opts.run_dir / RESULTS_FILE
        from .store import read_records, verify_file

        rep = verify_file(results_path)
        records = read_records(results_path) if rep.ok else []
        latest = _latest_by_key(records)
        planned_keys = {t.key for t in tasks}
        missing = [k for k in planned_keys if k not in latest]
        by_status = Counter(r["status"] for r in latest.values())
        by_model = Counter(r["model_id"] for r in latest.values())
        by_category = Counter(r["category"] for r in latest.values())
        prior_models = (prior or {}).get("models", {})
        model_snapshots = {**prior_models, **{m.id: m.snapshot() for m in models}}
        sessions = [*(prior or {}).get("sessions", []), session]
        complete = not missing and self.stop_reason is None
        manifest = {
            "manifest_version": 1,
            "run_id": opts.run_id,
            "label": opts.label or (prior or {}).get("label"),
            "purpose": opts.purpose,
            "status": "complete" if complete else "incomplete",
            "stop_reason": self.stop_reason if not complete else None,
            "created_utc": (prior or {}).get("created_utc") or session["started_utc"],
            "updated_utc": utc_now_iso(),
            "question_set_version": opts.question_set,
            "preregistration": opts.prereg_ref,
            "question_set_fingerprint": question_set_fingerprint(opts.question_set),
            "call_config": call_config,
            "config": self.run_cfg,
            "samples": opts.samples,
            "models": model_snapshots,
            "planned_calls_this_session": len(tasks),
            "missing_calls_this_session": len(missing),
            "record_count": rep.records,
            "unique_calls": len(latest),
            "final_record_sha256": rep.final_hash if rep.ok else None,
            "chain_ok": rep.ok,
            "results_file": RESULTS_FILE,
            "results_file_sha256": file_sha256(results_path) if results_path.exists() else None,
            "counts": {
                "by_status": dict(sorted(by_status.items())),
                "by_model": dict(sorted(by_model.items())),
                "by_category": dict(sorted(by_category.items())),
            },
            "cost_usd": round(sum(float(r.get("cost_usd") or 0) for r in records), 6),
            "skipped_items": sorted({f"{s.model_id}:{s.question_id}: {s.reason}" for s in skipped}),
            "recovered_fragments": [*(prior or {}).get("recovered_fragments", []), *recovered],
            "sessions": sessions,
            "integrity": {
                "hash_algorithm": "sha256",
                "genesis_prev_hash": GENESIS,
                "line_format": LINE_FORMAT,
                "canonical_json": "sorted keys, separators (',', ':'), UTF-8, no ASCII escaping, no NaN",
            },
        }
        manifest["config_sha256"] = sha256_hex(canonical_json(self.run_cfg))
        write_json(opts.run_dir / MANIFEST_FILE, manifest)
        status = manifest["status"] + (f" ({manifest['stop_reason']})" if manifest["stop_reason"] else "")
        self.out(
            f"manifest written: {rep.records} records, status {status}, final hash {str(manifest['final_record_sha256'])[:16]}…"
        )
        return manifest


def check_practice_target(opts: RunOptions) -> None:
    """A practice run never carries a pre-registration and is never written under data/runs/."""
    if not PRACTICE_RUN_ID_RE.match(opts.run_id):
        raise SystemExit(f"invalid practice run id '{opts.run_id}': use practice-<label>")
    if opts.prereg_ref is not None:
        raise SystemExit("a practice run cannot carry a pre-registration reference")
    real = (repo_root() / "data" / "runs").resolve()
    target = opts.run_dir.resolve()
    if target == real or real in target.parents:
        raise SystemExit(f"practice runs are never written under {real}")


def check_watch_target(opts: RunOptions) -> None:
    """A watch run never carries a pre-registration and is never written under data/runs/."""
    if not WATCH_RUN_ID_RE.match(opts.run_id):
        raise SystemExit(f"invalid watch run id '{opts.run_id}': use watch-<label>")
    if opts.prereg_ref is not None:
        raise SystemExit("a watch run cannot carry a pre-registration reference")
    real = (repo_root() / "data" / "runs").resolve()
    target = opts.run_dir.resolve()
    if target == real or real in target.parents:
        raise SystemExit(f"watch runs are never written under {real}")


def _read_json(path: Path) -> dict[str, Any] | None:
    import json

    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))
