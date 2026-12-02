"""`ledger practice`: run a question set against one local Ollama model, for $0 and without a pre-registration.

A practice run goes through the real code paths (rendering, the hash chain, the manifest, the rules-only
analysis), so you can audit a model on your own machine, or try a methodology change on a local model before
it reaches a registration. It is never a Model Ledger result, and it is kept apart from real runs:

- Only `provider: local` models (Ollama). The adapter sends no API key, and the cost cap is $0, so a practice
  run can never spend money, and a hosted model can never be run around the pre-registration gate.
- Records go to practice/<run-id>/ (gitignored), never data/runs/. A practice run id starts with `practice-`;
  real run ids start with the year, so the two can never collide, and `ledger run` rejects a practice id.
- Every record carries `preregistration: null`; the manifest has purpose "practice" and the label
  PRACTICE_LABEL. `ledger verify` checks all three, and fails a practice run found under data/runs/.

Layout of one practice run:

    <out>/<run-id>/results.jsonl     hash-chained raw records (verify with `ledger verify <out>/<run-id>`)
    <out>/<run-id>/manifest.json     purpose "practice", label PRACTICE_LABEL
    <out>/<run-id>/analysis/         rules-only analysis: no judges, and the configured fastembed model only
                                     if it is already cached (else the lexical embedder); nothing is downloaded
"""

from __future__ import annotations

import asyncio
import os
import sys
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx

from .analyze.embeddings import Embedder, FastEmbedEmbedder, LexicalEmbedder
from .config import ModelSpec, load_registry, load_run_config
from .providers import ProviderError, provider_class
from .providers.local import LocalProvider
from .questions import load_question_set
from .runner import PRACTICE_RUN_ID_RE, Runner, RunOptions
from .util import repo_root

PRACTICE_LABEL = "practice, not a Model Ledger result"
PRACTICE_DIR = "practice"
ANALYSIS_DIR = "analysis"
# Trees that hold real records. A practice run is never written inside one of them.
RECORD_TREES = ("data", "analysis", "baselines", "preregistration")


class PracticeError(Exception):
    pass


def new_run_id(model_id: str, now: datetime | None = None) -> str:
    """practice-<UTC time>-<model>, e.g. practice-20261119t140501z-local-llama-3-1-8b."""
    slug = "".join(c if c.isalnum() else "-" for c in model_id.lower()).strip("-")
    while "--" in slug:
        slug = slug.replace("--", "-")
    return f"practice-{(now or datetime.now(UTC)):%Y%m%dt%H%M%Sz}-{slug}"


def check_model(model: ModelSpec) -> None:
    if model.provider != "local":
        raise PracticeError(
            f"{model.id} uses provider '{model.provider}'. Practice runs only call local Ollama models "
            "(provider: local), so they never spend money; hosted models run only through `ledger run` "
            "under a registered pre-registration."
        )


def check_out(out: Path, root: Path) -> Path:
    out = out.resolve()
    for name in RECORD_TREES:
        tree = (root / name).resolve()
        if out == tree or tree in out.parents:
            raise PracticeError(
                f"{out} is inside {name}/, which holds real records; practice runs go elsewhere "
                f"(default: {PRACTICE_DIR}/)"
            )
    return out


async def check_ollama(model: ModelSpec) -> tuple[str, str] | None:
    """Fail fast, before anything is written, if Ollama is down or the model is not installed. Returns
    (weights digest, Ollama version). Does nothing for a provider class that is not Ollama's (tests)."""
    cls = provider_class(model.provider)
    if not issubclass(cls, LocalProvider):
        return None
    async with httpx.AsyncClient(timeout=httpx.Timeout(15.0)) as client:
        try:
            return await cls(None, client, model.base_url).identity(model.model_name)
        except ProviderError as e:
            raise PracticeError(str(e)) from None


class CachedFastEmbedEmbedder(FastEmbedEmbedder):
    """The configured fastembed model, loaded from the local cache only: it never downloads."""

    def __init__(self, model: str | None = None, chunk: int = 250):
        Embedder.__init__(self, model or "BAAI/bge-small-en-v1.5", chunk)
        from fastembed import TextEmbedding

        cache = os.environ.get("FASTEMBED_CACHE_PATH")
        kw: dict[str, Any] = {"cache_dir": cache} if cache else {}
        self._m = TextEmbedding(model_name=self.model, local_files_only=True, **kw)


def fastembed_cache_dir() -> Path:
    """fastembed's own default: FASTEMBED_CACHE_PATH, else <system temp>/fastembed_cache."""
    return Path(os.environ.get("FASTEMBED_CACHE_PATH") or Path(tempfile.gettempdir()) / "fastembed_cache")


def fastembed_cached(model: str) -> bool:
    d = fastembed_cache_dir()
    short = model.split("/")[-1].lower()
    return d.is_dir() and any(short in p.name.lower() for p in d.iterdir())


def practice_embedder(cfg: dict[str, Any], log=None) -> Embedder:
    """The configured fastembed model if it is already cached, else the lexical embedder. A practice run
    never downloads a model and never calls a paid embedding API."""
    log = log or (lambda s: print(s, file=sys.stderr))
    backend = cfg.get("backend", "fastembed")
    chunk = int(cfg.get("chunk_words", 250))
    if backend == "fastembed":
        model = cfg.get("model") or "BAAI/bge-small-en-v1.5"
        if fastembed_cached(model):
            try:
                return CachedFastEmbedEmbedder(model, chunk)
            except Exception as e:  # fastembed not installed, or an incomplete cache
                log(f"fastembed {model} could not be loaded from the cache ({type(e).__name__})")
        else:
            log(f"fastembed {model} is not cached")
    elif backend != "lexical":
        log(f"embedding backend '{backend}' is a paid API and is not used in practice runs")
    if backend != "lexical":
        log("  using the lexical embedder: consistency and drift numbers are lexical, not semantic")
    return LexicalEmbedder(None, chunk)


def run_practice(
    model_id: str,
    *,
    questions_version: str | None = None,
    samples: int | None = None,
    question_ids: list[str] | None = None,
    out: Path | None = None,
    run_id: str | None = None,
    log=None,
) -> dict[str, Any]:
    """Collect and analyze one practice run. Raises PracticeError before writing anything if it is refused."""
    log = log or (lambda s: print(s, file=sys.stderr))
    root = repo_root()
    reg = load_registry()
    run_cfg = load_run_config()
    if model_id in ("", "all") or "," in model_id:
        raise PracticeError("give exactly one model id (a practice run calls one local model)")
    try:
        (model,) = reg.select(model_id)
    except ValueError as e:
        raise PracticeError(str(e)) from None
    check_model(model)
    qs = questions_version or run_cfg["question_set"]
    try:
        questions = load_question_set(qs)
    except (ValueError, FileNotFoundError) as e:
        raise PracticeError(str(e)) from None
    if question_ids:
        wanted = set(question_ids)
        questions = [q for q in questions if q.id in wanted]
        unknown = sorted(wanted - {q.id for q in questions})
        if unknown:
            raise PracticeError(f"not in questions/{qs}: {', '.join(unknown)}")
    n = int(samples if samples is not None else run_cfg["samples"])
    if n < 1:
        raise PracticeError("--samples must be at least 1")
    out_dir = check_out(Path(out) if out else root / PRACTICE_DIR, root)
    rid = run_id or new_run_id(model.id)
    if not PRACTICE_RUN_ID_RE.match(rid):
        raise PracticeError(f"invalid practice run id '{rid}': use practice-<label>")

    opts = RunOptions(
        run_id=rid,
        question_set=qs,
        samples=n,
        temperature=run_cfg["temperature"],
        max_tokens=int(run_cfg["max_tokens"]),
        system_prompt=run_cfg["system_prompt"],
        cost_cap_usd=0.0,  # local calls cost nothing; a priced entry stops before its first call
        label=PRACTICE_LABEL,
        allow_unpriced=True,
        purpose="practice",
        prereg_ref=None,
        data_dir=out_dir,
    )
    runner = Runner(opts, reg, questions, run_cfg, out=log)
    tasks, _ = runner.prepare([model])
    if not tasks:
        raise PracticeError(f"no prompts render for {model.id} from questions/{qs}")
    ident = asyncio.run(check_ollama(model))
    if ident:
        log(f"Ollama {ident[1]}: {model.model_name} @sha256:{ident[0][:12]}…")
    log(f"practice run ({PRACTICE_LABEL}): {model.id}, questions/{qs}, {n} sample(s), {len(tasks)} calls")
    manifest = asyncio.run(runner.run([model]))

    analysis_dir = None
    if manifest["chain_ok"]:
        analysis_dir = opts.run_dir / ANALYSIS_DIR
        prompts = len({(t.item.item_id, t.variant) for t in tasks})
        _analyze(rid, questions, run_cfg, out_dir, analysis_dir, prompts=prompts, log=log)
    return {"run_dir": opts.run_dir, "analysis_dir": analysis_dir, "manifest": manifest}


def _analyze(run_id, questions, run_cfg, data_dir: Path, out_dir: Path, *, prompts: int, log) -> None:
    """The rules-only analysis, scored with the current config/run.yaml settings (what a registration made
    now would lock), into the practice tree."""
    from .analyze.pipeline import analyze
    from .prereg import scoring_config

    analyze(
        run_id,
        questions=questions,
        scoring_cfg=scoring_config(run_cfg, max(1, prompts)),
        judge_cfg=dict(run_cfg["analysis"]["judges"]),
        judge_models=[],
        run_cfg=run_cfg,
        embedder=practice_embedder(run_cfg["analysis"]["embedding"], log),
        prereg_ref=None,
        prev=None,
        use_judges=False,
        data_dir=data_dir,
        out_dir=out_dir,
        log=log,
    )
