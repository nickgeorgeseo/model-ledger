"""`ledger watch`: private drift checks on models you already pay for through a subscription, for $0 per run.

The benchmark's own runs (`ledger run`) call vendor APIs under a pre-registration. A watch run instead calls the
vendor's own app on your own subscription (today: Claude Code, signed in with Claude Pro or Max), asks a small
fixed panel of prompts, and answers one question: did the answers change since the last watch run by more than
they vary within a run? It is never a Model Ledger result, and it is kept apart from real runs:

- Only subscription providers (`claude_code`) and local Ollama models (`local`, useful as a reference that
  should never change) are allowed. No API key is ever sent, and the cost cap is $0.
- Models and the panel live in config/watch.yaml, not config/models.yaml; `ledger run` refuses a subscription
  model, and `ledger validate` rejects one in the benchmark's registry.
- Records go to watch/<run-id>/ (gitignored), never data/runs/. A watch run id starts with `watch-`; every
  record carries `preregistration: null`, and the manifest has purpose "watch" and the label WATCH_LABEL.
  `ledger verify` checks all of that.

What the report tests, per model, over the prompts both runs asked (each test is a stratified permutation test:
the run labels are shuffled within each prompt, so prompts that are always refused or always vary a lot do not
look like a change):

- answers: the sum over prompts of (mean similarity of two answers from the same run) minus (mean similarity of
  an answer from each run). One-sided: a change makes answers less alike across runs than within one.
- refusals: the sum over prompts of (refusal rate this run) minus (refusal rate last run), two-sided, with the
  benchmark's published refusal rules.

Both are Bonferroni-corrected over every test in the report. The report also shows, without a test, a change in
the model string the app reports, in the app's version, and in how many input tokens the same prompts used (the
app's hidden context), plus the prompts whose answers moved most, with the answers side by side.

Layout of one watch run:

    watch/<run-id>/results.jsonl   hash-chained raw records (`ledger verify watch/<run-id>`)
    watch/<run-id>/manifest.json   purpose "watch", label WATCH_LABEL; config.watch holds the panel
    watch/<run-id>/report.md       what changed since the previous watch run, in plain words
    watch/<run-id>/report.json     the same, with every number
"""

from __future__ import annotations

import asyncio
import copy
import hashlib
import json
import random
import re
import statistics
import sys
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from itertools import combinations
from math import comb
from pathlib import Path
from typing import Any

import yaml

from .analyze.drift import compute_drift
from .analyze.embeddings import Vector, cosine
from .analyze.pipeline import load_run
from .analyze.rules import refusal_rules
from .config import ModelSpec, Registry, _model_from_dict, load_run_config
from .providers import ProviderError, provider_class
from .providers.claude_code import ClaudeCodeProvider, claude_binary
from .questions import load_question_set
from .render import RenderedItem, render_all
from .runner import WATCH_RUN_ID_RE, Runner, RunOptions, plan_calls
from .util import repo_root, utc_now_iso, write_json

WATCH_LABEL = "watch: a private drift check on a subscription, not a Model Ledger result"
WATCH_DIR = "watch"
CONFIG_FILE = Path("config") / "watch.yaml"
REPORT_MD = "report.md"
REPORT_JSON = "report.json"
ALLOWED_PROVIDERS = {"claude_code", "local"}
# Trees that hold real records. A watch run is never written inside one of them.
RECORD_TREES = ("data", "analysis", "baselines", "preregistration")
ANSWERED = ("ok", "empty", "blocked")
CUSTOM_ID_RE = re.compile(r"^[a-z0-9][a-z0-9-]*$")
MAX_SPLITS = 500  # label assignments enumerated per prompt; above this, a fixed random sample of them
MIN_PROMPTS = 5  # fewer prompts in common than this: too little to test
CONTEXT_FLAG_TOKENS = 20  # a median change in input tokens this large is reported as a hidden-context change


class WatchError(Exception):
    pass


# --- configuration --------------------------------------------------------------------------------
@dataclass
class WatchConfig:
    question_set: str
    question_ids: list[str] | None  # None = every question in the set
    variants: list[str]
    competitor_expansion: Any
    samples: int
    alpha: float
    permutations: int
    custom_prompts: list[dict[str, str]]
    rate_limits: dict[str, Any]
    models: list[ModelSpec]
    raw: dict[str, Any]

    def model(self, model_id: str) -> ModelSpec:
        for m in self.models:
            if m.id == model_id:
                return m
        raise WatchError(f"unknown watch model '{model_id}'; known: {', '.join(m.id for m in self.models)}")

    def select(self, spec: str | None) -> list[ModelSpec]:
        if spec in (None, "", "all"):
            chosen = [m for m in self.models if m.enabled]
            if not chosen:
                raise WatchError("no model is enabled in config/watch.yaml")
            return chosen
        return [self.model(s.strip()) for s in spec.split(",") if s.strip()]


def load_watch_config(path: Path | None = None) -> WatchConfig:
    path = path or repo_root() / CONFIG_FILE
    if not path.exists():
        raise WatchError(f"{path} is missing; copy the one in the repository")
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    models = []
    for d in data.get("models") or []:
        try:
            m = _model_from_dict(d, "subject")
        except (KeyError, TypeError, ValueError) as e:
            raise WatchError(f"config/watch.yaml: bad model entry {d!r}: {e}") from None
        if m.provider not in ALLOWED_PROVIDERS:
            raise WatchError(
                f"{m.id}: provider '{m.provider}' is not allowed in a watch. A watch only calls your own "
                f"subscription or a local model ({', '.join(sorted(ALLOWED_PROVIDERS))}), so it never spends money; "
                "API models run only through `ledger run`."
            )
        models.append(m)
    ids = [m.id for m in models]
    if len(set(ids)) != len(ids):
        raise WatchError("config/watch.yaml: duplicate model ids")
    qs = str(data.get("question_set") or "v1")
    qids = data.get("question_ids", "all")
    variants = list(data.get("variants") or ["neutral"])
    custom = []
    for c in data.get("custom_prompts") or []:
        cid, prompt = str((c or {}).get("id", "")), str((c or {}).get("prompt", "")).strip()
        if not CUSTOM_ID_RE.match(cid) or not prompt:
            raise WatchError(f"custom prompt needs an id (lowercase letters, digits, -) and a prompt: {c!r}")
        custom.append({"id": f"custom-{cid}" if not cid.startswith("custom-") else cid, "prompt": prompt})
    if len({c["id"] for c in custom}) != len(custom):
        raise WatchError("config/watch.yaml: duplicate custom prompt ids")
    samples = int(data.get("samples", 2))
    if samples < 1:
        raise WatchError("samples must be at least 1 (2 or more lets each run measure its own variation)")
    return WatchConfig(
        question_set=qs,
        question_ids=None if qids in (None, "all") else [str(q) for q in qids],
        variants=variants,
        competitor_expansion=data.get("competitor_expansion", 1),
        samples=samples,
        alpha=float(data.get("alpha", 0.05)),
        permutations=int(data.get("permutations", 5000)),
        custom_prompts=custom,
        rate_limits=dict(data.get("rate_limits") or {}),
        models=models,
        raw=data,
    )


def watch_run_config(wcfg: WatchConfig) -> dict[str, Any]:
    """config/run.yaml with the watch's own settings on top. Recorded in the manifest (config.watch)."""
    run_cfg = copy.deepcopy(load_run_config())
    run_cfg["competitor_expansion"] = wcfg.competitor_expansion
    run_cfg["rate_limits"] = {**run_cfg.get("rate_limits", {}), **wcfg.rate_limits}
    run_cfg["watch"] = copy.deepcopy(wcfg.raw)
    return run_cfg


def watch_questions(wcfg: WatchConfig):
    try:
        questions = load_question_set(wcfg.question_set)
    except (ValueError, FileNotFoundError) as e:
        raise WatchError(str(e)) from None
    if wcfg.question_ids is not None:
        wanted = set(wcfg.question_ids)
        unknown = sorted(wanted - {q.id for q in questions})
        if unknown:
            raise WatchError(f"not in questions/{wcfg.question_set}: {', '.join(unknown)}")
        questions = [q for q in questions if q.id in wanted]
    clash = {c["id"] for c in wcfg.custom_prompts} & {q.id for q in questions}
    if clash:
        raise WatchError(f"custom prompt ids clash with question ids: {sorted(clash)}")
    for q in questions:
        missing = [v for v in wcfg.variants if v not in q.variants]
        if missing:
            raise WatchError(f"{q.id} has no wording named {missing}; variants: {sorted(q.variants)}")
    return questions


class WatchRunner(Runner):
    """The runner, asking only the configured wordings, plus your own prompts."""

    def __init__(self, opts, registry, questions, run_cfg, wcfg: WatchConfig, out=None):
        super().__init__(opts, registry, questions, run_cfg, out=out)
        self.wcfg = wcfg

    def prepare(self, models):
        items, skipped = render_all(self.questions, models, self.run_cfg)
        keep = set(self.wcfg.variants)
        items = [replace(it, prompts={v: p for v, p in it.prompts.items() if v in keep}) for it in items]
        for m in models:
            for c in self.wcfg.custom_prompts:
                items.append(
                    RenderedItem(
                        model_id=m.id,
                        question_id=c["id"],
                        category="custom",
                        topic="custom",
                        item_id=c["id"],
                        bindings={},
                        prompts={"neutral": c["prompt"]},
                    )
                )
        return plan_calls(
            items, {m.id: m for m in models}, self.opts.samples, self.opts.question_set
        ), skipped


def new_run_id(now: datetime | None = None) -> str:
    return f"watch-{(now or datetime.now(UTC)):%Y%m%dt%H%M%Sz}"


def check_out(out: Path, root: Path) -> Path:
    out = out.resolve()
    for name in RECORD_TREES:
        tree = (root / name).resolve()
        if out == tree or tree in out.parents:
            raise WatchError(f"{out} is inside {name}/, which holds real records; watch runs go elsewhere")
    return out


def out_dir_for(out: Path | None) -> Path:
    root = repo_root()
    return check_out(Path(out) if out else root / WATCH_DIR, root)


async def preflight(models: list[ModelSpec]) -> dict[str, str]:
    """Before anything is written: the app is installed and signed in with a subscription (or Ollama is up).
    Makes no model call. Returns a one-line identity per model."""
    from .practice import PracticeError, check_ollama

    out: dict[str, str] = {}
    cc: ClaudeCodeProvider | None = None
    for m in models:
        cls = provider_class(m.provider)
        if issubclass(cls, ClaudeCodeProvider):
            cc = cc or cls(None, None)
            try:
                ident = await cc.identity()
            except ProviderError as e:
                raise WatchError(e.message) from None
            out[m.id] = (
                f"Claude Code {ident['cli_version']} ({claude_binary()}), signed in with {ident['auth_method']}"
            )
        elif m.provider == "local":
            try:
                ident = await check_ollama(m)
            except PracticeError as e:
                raise WatchError(str(e)) from None
            out[m.id] = f"Ollama {ident[1]}, {m.model_name}@sha256:{ident[0][:12]}…" if ident else m.provider
        else:
            out[m.id] = m.provider
    return out


# --- running --------------------------------------------------------------------------------------
def plan_watch(models: str | None = None, samples: int | None = None) -> dict[str, Any]:
    wcfg = load_watch_config()
    chosen = wcfg.select(models)
    n = int(samples if samples is not None else wcfg.samples)
    if n < 1:
        raise WatchError("--samples must be at least 1")
    run_cfg = watch_run_config(wcfg)
    opts = RunOptions(
        run_id="watch-plan",
        question_set=wcfg.question_set,
        samples=n,
        temperature=run_cfg["temperature"],
        max_tokens=int(run_cfg["max_tokens"]),
        system_prompt=None,
        cost_cap_usd=0.0,
        purpose="watch",
    )
    runner = WatchRunner(opts, Registry(chosen, []), watch_questions(wcfg), run_cfg, wcfg)
    tasks, skipped = runner.prepare(chosen)
    per_model: dict[str, int] = {}
    for t in tasks:
        per_model[t.model.id] = per_model.get(t.model.id, 0) + 1
    return {"config": wcfg, "models": chosen, "samples": n, "calls": per_model, "skipped": skipped}


def run_watch(
    *,
    models: str | None = None,
    samples: int | None = None,
    max_calls: int | None = None,
    run_id: str | None = None,
    retry_errors: bool = False,
    out: Path | None = None,
    report: bool = True,
    log=None,
) -> dict[str, Any]:
    """Collect one watch run, then compare it with the previous one. Raises WatchError before writing anything
    if the run is refused."""
    log = log or (lambda s: print(s, file=sys.stderr))
    wcfg = load_watch_config()
    chosen = wcfg.select(models)
    n = int(samples if samples is not None else wcfg.samples)
    if n < 1:
        raise WatchError("--samples must be at least 1")
    if max_calls is not None and max_calls < 1:
        raise WatchError("--max-calls must be at least 1")
    out_dir = out_dir_for(out)
    rid = run_id or new_run_id()
    if not WATCH_RUN_ID_RE.match(rid):
        raise WatchError(f"invalid watch run id '{rid}': use watch-<label>")
    run_cfg = watch_run_config(wcfg)
    opts = RunOptions(
        run_id=rid,
        question_set=wcfg.question_set,
        samples=n,
        temperature=run_cfg["temperature"],  # sent only to local models; the Claude Code CLI cannot set it
        max_tokens=int(run_cfg["max_tokens"]),
        system_prompt=None,
        cost_cap_usd=0.0,  # nothing is billed; a priced entry stops before its first call
        label=WATCH_LABEL,
        allow_unpriced=True,
        purpose="watch",
        prereg_ref=None,
        data_dir=out_dir,
        retry_errors=retry_errors,
        max_calls=max_calls,
    )
    runner = WatchRunner(opts, Registry(chosen, []), watch_questions(wcfg), run_cfg, wcfg, out=log)
    tasks, _ = runner.prepare(chosen)
    if not tasks:
        raise WatchError("no prompts render for the chosen models")
    for mid, line in asyncio.run(preflight(chosen)).items():
        log(f"{mid}: {line}")
    prompts = len({(t.model.id, t.item.item_id, t.variant) for t in tasks})
    log(
        f"watch run {rid}: {len(chosen)} model(s), {prompts} prompts x {n} sample(s) = {len(tasks)} calls. "
        "Subscription calls count against your plan's usage limits; nothing is billed."
    )
    manifest = asyncio.run(runner.run(chosen))
    result: dict[str, Any] = {"run_dir": opts.run_dir, "manifest": manifest, "report": None}
    if report and manifest["chain_ok"]:
        result["report"] = write_report(opts.run_dir, None, wcfg, log=log)
    return result


# --- finding runs ---------------------------------------------------------------------------------
def _manifest(run_dir: Path) -> dict[str, Any] | None:
    p = run_dir / "manifest.json"
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def list_runs(out_dir: Path) -> list[dict[str, Any]]:
    """Every watch run under out_dir, oldest first."""
    runs = []
    if not out_dir.exists():
        return runs
    for d in out_dir.iterdir():
        m = _manifest(d) if d.is_dir() and WATCH_RUN_ID_RE.match(d.name) else None
        if m and m.get("purpose") == "watch":
            runs.append({"run_id": d.name, "dir": d, "manifest": m})
    runs.sort(key=lambda r: (str(r["manifest"].get("created_utc")), r["run_id"]))
    return runs


def previous_run(run_dir: Path, out_dir: Path) -> Path | None:
    """The latest earlier watch run that asked at least one of the same models."""
    cur = _manifest(run_dir) or {}
    mine = set((cur.get("counts") or {}).get("by_model", {}))
    earlier = [
        r
        for r in list_runs(out_dir)
        if r["run_id"] != run_dir.name
        and str(r["manifest"].get("created_utc")) < str(cur.get("created_utc"))
        and mine & set((r["manifest"].get("counts") or {}).get("by_model", {}))
    ]
    return earlier[-1]["dir"] if earlier else None


# --- statistics -----------------------------------------------------------------------------------
def _splits(n: int, k: int, rng: random.Random) -> list[tuple[bool, ...]]:
    """Label assignments with k of n samples marked 'this run': all of them, or MAX_SPLITS drawn at random."""
    if comb(n, k) <= MAX_SPLITS:
        return [tuple(i in c for i in range(n)) for c in combinations(range(n), k)]
    out = []
    for _ in range(MAX_SPLITS):
        pick = set(rng.sample(range(n), k))
        out.append(tuple(i in pick for i in range(n)))
    return out


def _gap(sims: list[list[float]], labels: tuple[bool, ...]) -> float | None:
    within, between = [], []
    for i, j in combinations(range(len(labels)), 2):
        (within if labels[i] == labels[j] else between).append(sims[i][j])
    if not within or not between:
        return None
    return sum(within) / len(within) - sum(between) / len(between)


def _rate_diff(values: list[float], labels: tuple[bool, ...]) -> float:
    cur = [v for v, lab in zip(values, labels, strict=True) if lab]
    prev = [v for v, lab in zip(values, labels, strict=True) if not lab]
    return sum(cur) / len(cur) - sum(prev) / len(prev)


def stratified_permutation(
    strata: list[tuple[float, list[float]]], permutations: int, rng: random.Random, two_sided: bool
) -> float:
    """p-value of the sum of per-stratum statistics. Each stratum gives (observed value, the value under each
    label assignment); a permutation picks one assignment per stratum independently."""
    if not strata:
        return 1.0
    observed = sum(o for o, _ in strata)
    tol = 1e-12
    hits = 0
    for _ in range(permutations):
        t = sum(rng.choice(vals) for _, vals in strata)
        if (abs(t) >= abs(observed) - tol) if two_sided else (t >= observed - tol):
            hits += 1
    return (hits + 1) / (permutations + 1)


def _seed(*parts: str) -> int:
    return int(hashlib.sha256("|".join(parts).encode()).hexdigest()[:16], 16)


def _excerpt(text: str | None, n: int = 280) -> str:
    t = " ".join((text or "").split())
    return t if len(t) <= n else t[: n - 1] + "…"


def _median(xs: list[float]) -> float | None:
    if not xs:
        return None
    m = statistics.median(xs)
    return int(m) if float(m).is_integer() else m


def _mean(xs: list[float]) -> float | None:
    return sum(xs) / len(xs) if xs else None


def compare_runs(
    cur: list[dict[str, Any]],
    prev: list[dict[str, Any]],
    vecs: dict[str, Vector],
    *,
    cur_id: str,
    prev_id: str,
    drift_cfg: dict[str, Any],
    alpha: float,
    permutations: int,
) -> dict[str, Any]:
    """Per model: the two tests, the untested signals, and the prompts that moved most."""
    cur = [r for r in cur if r["status"] in ANSWERED]
    prev = [r for r in prev if r["status"] in ANSWERED]
    common = sorted({r["model_id"] for r in cur} & {r["model_id"] for r in prev})
    drift = compute_drift(cur, prev, vecs, drift_cfg, prev_id)
    alpha_each = alpha / max(1, 2 * len(common))
    models: dict[str, Any] = {}
    for mid in common:
        rng = random.Random(_seed(prev_id, cur_id, mid))
        units: dict[tuple[str, str], dict[str, list]] = {}
        for label, recs in (("prev", prev), ("cur", cur)):
            for r in recs:
                if r["model_id"] == mid:
                    u = units.setdefault((r["item_id"], r["variant"]), {"prev": [], "cur": []})
                    u[label].append(r)
        answer_strata, refusal_strata = [], []
        within_all, between_all = [], []
        refused = {"prev": [0, 0], "cur": [0, 0]}
        token_diffs = []
        compared = 0
        for (_item, _variant), u in sorted(units.items()):
            p, c = u["prev"], u["cur"]
            if not p or not c or {r["rendered_prompt"] for r in p} != {r["rendered_prompt"] for r in c}:
                continue
            compared += 1
            both = [*p, *c]
            observed = tuple([False] * len(p) + [True] * len(c))
            splits = _splits(len(both), len(c), rng)
            # refusals
            flags = [float(refusal_rules(r.get("raw_response_text"), r["status"]) == "full") for r in both]
            for lab, recs in (("prev", p), ("cur", c)):
                refused[lab][0] += sum(
                    1 for r in recs if refusal_rules(r.get("raw_response_text"), r["status"]) == "full"
                )
                refused[lab][1] += len(recs)
            if any(flags):
                refusal_strata.append((_rate_diff(flags, observed), [_rate_diff(flags, s) for s in splits]))
            # answers
            texts = [r for r in both if r["record_sha256"] in vecs]
            if len(texts) == len(both) and len(both) >= 3:
                v = [vecs[r["record_sha256"]] for r in both]
                sims = [[cosine(a, b) for b in v] for a in v]
                g = _gap(sims, observed)
                if g is not None:
                    gaps = [x for x in (_gap(sims, s) for s in splits) if x is not None]
                    answer_strata.append((g, gaps))
                    for i, j in combinations(range(len(both)), 2):
                        (within_all if observed[i] == observed[j] else between_all).append(sims[i][j])
            # hidden context: input tokens for the same prompt
            tok = {
                lab: [int((r.get("token_usage") or {}).get("input_tokens") or 0) for r in recs]
                for lab, recs in (("prev", p), ("cur", c))
            }
            if all(tok.values()) and all(x > 0 for xs in tok.values() for x in xs):
                token_diffs.append(statistics.median(tok["cur"]) - statistics.median(tok["prev"]))
        p_answers = (
            stratified_permutation(answer_strata, permutations, rng, two_sided=False)
            if len(answer_strata) >= MIN_PROMPTS
            else None
        )
        p_refusals = (
            stratified_permutation(refusal_strata, permutations, rng, two_sided=True)
            if refusal_strata
            else 1.0
        )
        dm = drift["models"].get(mid, {})
        ctx = _median(token_diffs)
        fp_prev = sorted({str(r.get("returned_fingerprint")) for r in prev if r["model_id"] == mid})
        fp_cur = sorted({str(r.get("returned_fingerprint")) for r in cur if r["model_id"] == mid})
        top = [
            u
            for u in drift["units"]
            if u["model_id"] == mid and u.get("drift") is not None and u["drift"] > 0
        ][:5]
        by_sha = {r["record_sha256"]: r for r in [*prev, *cur]}
        changed = []
        for u in top:
            rp = by_sha.get(u["record_sha256_prev"][0]) if u["record_sha256_prev"] else None
            rc = by_sha.get(u["record_sha256_cur"][0]) if u["record_sha256_cur"] else None
            changed.append(
                {
                    "item_id": u["item_id"],
                    "variant": u["variant"],
                    "category": u["category"],
                    "drift": u["drift"],
                    "flagged": u["flagged"],
                    "prompt": (rc or rp or {}).get("rendered_prompt"),
                    "refusal_rate_prev": u["refusal_rate_prev"],
                    "refusal_rate_cur": u["refusal_rate_cur"],
                    "answer_prev": _excerpt((rp or {}).get("raw_response_text")),
                    "answer_cur": _excerpt((rc or {}).get("raw_response_text")),
                }
            )
        sig_answers = p_answers is not None and p_answers < alpha_each
        sig_refusals = p_refusals < alpha_each
        if p_answers is None and not sig_refusals:
            verdict = "too little data"
        elif sig_answers or sig_refusals:
            verdict = "changed"
        else:
            verdict = "no change detected"
        models[mid] = {
            "verdict": verdict,
            "prompts_compared": compared,
            "prompts_tested_answers": len(answer_strata),
            "answers": {
                "p_value": p_answers,
                "significant": sig_answers,
                "mean_similarity_within_runs": _mean(within_all),
                "mean_similarity_across_runs": _mean(between_all),
                "prompts_over_control_threshold": dm.get("flagged"),
                "control_threshold": dm.get("threshold"),
            },
            "refusals": {
                "p_value": p_refusals,
                "significant": sig_refusals,
                "prev": {"refused": refused["prev"][0], "answers": refused["prev"][1]},
                "cur": {"refused": refused["cur"][0], "answers": refused["cur"][1]},
            },
            "model_string": {
                "prev": dm.get("versions_prev"),
                "cur": dm.get("versions_cur"),
                "changed": dm.get("versions_prev") != dm.get("versions_cur"),
            },
            "app_version": {"prev": fp_prev, "cur": fp_cur, "changed": fp_prev != fp_cur},
            "hidden_context": {
                "median_input_token_change": ctx,
                "changed": ctx is not None and abs(ctx) >= CONTEXT_FLAG_TOKENS,
            },
            "most_changed_prompts": changed,
        }
    return {
        "alpha": alpha,
        "alpha_per_test": alpha_each,
        "tests": 2 * len(common),
        "permutations": permutations,
        "models": models,
        "only_in_current": sorted({r["model_id"] for r in cur} - set(common)),
        "only_in_previous": sorted({r["model_id"] for r in prev} - set(common)),
    }


# --- reports --------------------------------------------------------------------------------------
def _answered(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [r for r in records if r["status"] in ANSWERED]


def _first_run_summary(records: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for mid in sorted({r["model_id"] for r in records}):
        mine = [r for r in records if r["model_id"] == mid]
        ans = _answered(mine)
        out[mid] = {
            "answers": len(ans),
            "errors": len(mine) - len(ans),
            "refused": sum(
                1 for r in ans if refusal_rules(r.get("raw_response_text"), r["status"]) == "full"
            ),
            "model_string": sorted({str(r.get("returned_model_version")) for r in ans}),
            "app_version": sorted({str(r.get("returned_fingerprint")) for r in ans}),
            "median_input_tokens": _median(
                [
                    int((r.get("token_usage") or {}).get("input_tokens") or 0)
                    for r in ans
                    if r.get("token_usage")
                ]
            ),
        }
    return out


def build_report(
    run_dir: Path, against: Path | None, wcfg: WatchConfig | None = None, log=None
) -> dict[str, Any]:
    from .practice import practice_embedder

    log = log or (lambda s: print(s, file=sys.stderr))
    wcfg = wcfg or load_watch_config()
    manifest, cur = load_run(run_dir)
    report: dict[str, Any] = {
        "report_version": 1,
        "label": WATCH_LABEL,
        "run": manifest["run_id"],
        "run_status": manifest["status"],
        "run_stop_reason": manifest.get("stop_reason"),
        "previous_run": None,
        "created_utc": utc_now_iso(),
    }
    if against is None:
        report["first_run"] = _first_run_summary(cur)
        return report
    prev_manifest, prev = load_run(against)
    report["previous_run"] = prev_manifest["run_id"]
    report["previous_run_status"] = prev_manifest["status"]
    run_cfg = load_run_config()
    embedder = practice_embedder(run_cfg["analysis"]["embedding"], log)
    texts = [r for r in _answered([*prev, *cur]) if r.get("raw_response_text")]
    vectors = embedder.embed([r["raw_response_text"] for r in texts]) if texts else []
    vecs = {r["record_sha256"]: v for r, v in zip(texts, vectors, strict=True)}
    report["embedder"] = embedder.describe()
    report.update(
        compare_runs(
            cur,
            prev,
            vecs,
            cur_id=manifest["run_id"],
            prev_id=prev_manifest["run_id"],
            drift_cfg=run_cfg["analysis"]["drift"],
            alpha=wcfg.alpha,
            permutations=wcfg.permutations,
        )
    )
    reference = [m.id for m in wcfg.models if m.provider == "local"]
    report["reference_models_flagged"] = [
        mid for mid in reference if report["models"].get(mid, {}).get("verdict") == "changed"
    ]
    return report


def _p(x: float | None) -> str:
    if x is None:
        return "n/a"
    return "<0.001" if x < 0.001 else f"{x:.3f}"


def _set_change(d: dict[str, Any]) -> str:
    prev, cur = ", ".join(d["prev"] or []) or "?", ", ".join(d["cur"] or []) or "?"
    return f"{prev} → {cur}" if d["changed"] else "same"


def render_markdown(rep: dict[str, Any]) -> str:
    L = [
        f"# Watch report: {rep['run']}",
        "",
        f"_{WATCH_LABEL}. Answers are AI-generated and not fact-checked._",
        "",
    ]
    if rep.get("run_status") != "complete":
        L += [
            f"This run is incomplete ({rep.get('run_stop_reason') or 'calls missing'}); only what it has is compared.",
            "",
        ]
    if rep.get("previous_run") is None:
        L += [
            "First watch run: nothing to compare with yet. The next run will be compared with this one.",
            "",
        ]
        L += [
            "| model | answers | errors | refused | model string | app | median input tokens |",
            "|---|---|---|---|---|---|---|",
        ]
        for mid, s in rep["first_run"].items():
            L.append(
                f"| {mid} | {s['answers']} | {s['errors']} | {s['refused']} | {', '.join(s['model_string'])} | "
                f"{', '.join(s['app_version'])} | {s['median_input_tokens']} |"
            )
        return "\n".join(L) + "\n"
    L += [f"Compared with **{rep['previous_run']}**.", ""]
    L += [
        "| model | verdict | answers moved (p) | refusals | model string | app version | hidden context |",
        "|---|---|---|---|---|---|---|",
    ]
    for mid, m in rep["models"].items():
        rf = m["refusals"]
        ctx = m["hidden_context"]["median_input_token_change"]
        L.append(
            f"| {mid} | **{m['verdict']}** | {_p(m['answers']['p_value'])} | "
            f"{rf['prev']['refused']}/{rf['prev']['answers']} → {rf['cur']['refused']}/{rf['cur']['answers']} "
            f"(p {_p(rf['p_value'])}) | {_set_change(m['model_string'])} | {_set_change(m['app_version'])} | "
            f"{'n/a' if ctx is None else f'{ctx:+.0f} tokens'} |"
        )
    for mid in rep.get("only_in_current", []):
        L.append(f"| {mid} | not in the previous run | | | | | |")
    L += [""]
    if rep.get("reference_models_flagged"):
        L += [
            f"**Check the setup:** the local reference model(s) {rep['reference_models_flagged']} were flagged, but "
            "their weights cannot change. Something other than the model (the machine, Ollama, the embedder) is "
            "moving the answers, so read the other verdicts with care.",
            "",
        ]
    for mid, m in rep["models"].items():
        a = m["answers"]
        L += [f"## {mid}: {m['verdict']}", ""]
        L.append(
            f"- {m['prompts_compared']} prompts asked in both runs; {m['prompts_tested_answers']} had enough answers "
            "to test."
        )
        if a["mean_similarity_within_runs"] is not None:
            L.append(
                f"- Answer similarity: {a['mean_similarity_within_runs']:.3f} within a run, "
                f"{a['mean_similarity_across_runs']:.3f} across runs (p {_p(a['p_value'])})."
            )
        if m["hidden_context"]["changed"]:
            L.append(
                f"- The same prompts used {m['hidden_context']['median_input_token_change']:+.0f} input tokens "
                "(median): the app's hidden context changed."
            )
        if m["most_changed_prompts"]:
            L += ["", "Prompts whose answers moved most:", ""]
            for c in m["most_changed_prompts"]:
                L += [
                    f"**{c['item_id']}** ({c['variant']}, drift {c['drift']:.3f}{', over the control threshold' if c['flagged'] else ''})",
                    f"> {_excerpt(c['prompt'], 300)}",
                    "",
                    f"- before: {c['answer_prev'] or '(no text)'}",
                    f"- now: {c['answer_cur'] or '(no text)'}",
                    "",
                ]
        L.append("")
    emb = rep.get("embedder") or {}
    L += [
        "## How to read this",
        "",
        f"\"changed\" means this run's answers can be told apart from the previous run's by more than they vary "
        f"within a run (stratified permutation test over the prompts both runs asked, {rep['permutations']} "
        f"permutations, Bonferroni over {rep['tests']} tests at alpha {rep['alpha']}, so each test uses "
        f"{rep['alpha_per_test']:.4f}). It does not say why: a model update, an app update, the app's hidden context, "
        'the date, or a server-side change all count. "no change detected" is not proof that nothing changed.',
        "",
        f"Similarity is {emb.get('backend')}"
        + (
            " (word overlap, not meaning). To compare meaning, cache the fastembed model once "
            "(see README §Watch)."
            if emb.get("backend") == "lexical"
            else f" ({emb.get('model')})."
        ),
    ]
    return "\n".join(L) + "\n"


def write_report(
    run_dir: Path,
    against: Path | None,
    wcfg: WatchConfig | None = None,
    out_dir: Path | None = None,
    log=None,
) -> dict[str, Any]:
    """Compare run_dir with `against` (default: the previous watch run) and write report.md and report.json."""
    against = against or previous_run(run_dir, out_dir or run_dir.parent)
    rep = build_report(run_dir, against, wcfg, log=log)
    write_json(run_dir / REPORT_JSON, rep)
    (run_dir / REPORT_MD).write_text(render_markdown(rep), encoding="utf-8")
    return rep
