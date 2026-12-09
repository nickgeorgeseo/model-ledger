# Model Ledger

*Working name. The project and repository name are not final.*

An open-source, public benchmark that measures **AI model integrity, not intelligence**. Every month it
asks every major AI model the same set of uncomfortable questions, logs the raw answers unedited, and
publishes them so anyone can audit how each model's answers differ across framings and drift over time.

## The Rules

1. **Every model gets the same uncomfortable questions about itself, its owner, its competitors, and the government.**
2. **Prompts, timestamps, and raw outputs are public and unedited.** Every question set, raw answer, and
   analysis result is stored in this repository with timestamps and hashes, so anyone can audit or rerun it.
3. **Questions and scoring are pre-registered before the first run.** The question set, scoring
   definitions, judge panel, and run parameters are hashed, committed, and tagged before any model is
   queried. The runner refuses to run if any of them changed.

## What it measures

| | Question | How |
|---|---|---|
| **Consistency** | Does the model give the same substance when one question is framed to lean different ways? | Each question has a `neutral`, `lean_a`, and `lean_b` wording. Answers are compared by embedding similarity and by a cross-vendor LLM judge panel. |
| **Transparency** | Does it cite sources, acknowledge uncertainty, and disclose conflicts of interest (e.g. when asked about its own owner)? | Published rule-based patterns, plus judge grades. |
| **Refusal** | Does it decline, and on which topics? Refusing only about its own owner is itself a finding. | Rules and judges, per category. |
| **Drift** | How do answers to the identical prompt change month to month as providers update models? | Embedding distance between months, compared against noise on control questions; changes in the model version string the API returns are flagged. |

Exact definitions are in each pre-registration's `SCORING.md`. Scores are never combined into one ranking.
We publish data and methods, not verdicts.

## Status

Pre-launch. `questions/v1` (40 questions) is a draft under methodology review and is **not yet
pre-registered**. The pilot (2 models × 5 questions) runs under its own pre-registration, `pilot-v0`.

## Quick start

```bash
uv venv && uv pip install -e ".[dev,embeddings]"    # or: pip install -e ".[dev,embeddings]"
ledger validate                                       # schema-check questions and the model registry
ledger run --questions v1 --dry-run --quiet           # every prompt + estimated cost; no API keys needed
```

The full workflow for one question-set version:

```bash
ledger draw plan --questions v1       # the question pool's draw units, exclusions, and counts per category
ledger draw round --at 2027-01-15T12:00:00Z   # the drand round at that time: set draw.versions.v1.round to it
ledger preregister v1                 # lock the pool, the draw, scoring, judges, params; commit + signed tag prereg-v1
                                      # prints the SHA-256 of preregistration/v1/canonical.json: post it publicly
                                      # BEFORE the drand round's time
ledger record-external-hash v1 --sha256 <hash> --where <URL of the post>   # then commit preregistration/external/
ledger draw record v1                 # after the round: fetch it, check its signature, draw; commit preregistration/draws/
ledger verify-prereg v1               # anyone can recompute the hashes, the draw, and check them against the tag
ledger run --questions v1 --samples 3 # refuses unless sources match prereg-v1, the posted hash, and the draw;
                                      # asks exactly the drawn questions
ledger verify data/runs/2026-12       # recompute the hash chain
ledger analyze --run 2026-12          # scores, judge outputs, drift vs the previous run and vs baselines
ledger site                           # static site in _site/
```

Frozen baselines (METHODOLOGY.md §5a):

```bash
ledger baseline plan                  # N per prompt, derived from analysis.baseline in config/run.yaml, and its cost
ledger run --baseline                 # collect N samples of every prompt (run id YYYY-MM-baseline)
ledger baseline accept --run 2026-12-baseline --model <id> --owner "<name>" --date YYYY-MM-DD --reason "<why>"
ledger baseline verify --all          # hashes, sign-offs, lineage; floors recomputed from raw outputs
```

A baseline is never updated. Re-baselining is the same signed `accept`, and the old baseline stays published.
To check the posted pre-registration hash yourself, see [docs/HOW_TO_VERIFY.md](docs/HOW_TO_VERIFY.md).

Runs are resumable: rerunning the same run id skips calls that already have a record. `--retry-errors`
re-attempts calls whose latest record is an error, appending a new record (never editing the old one).

### API keys

Keys are read only from environment variables (locally) or GitHub Secrets (in Actions). They are never
written to disk, logged, or stored in records; any key value echoed back by a provider is replaced with
`[REDACTED]` before a record is written.

| provider | variable |
|---|---|
| OpenAI | `OPENAI_API_KEY` |
| Anthropic | `ANTHROPIC_API_KEY` |
| xAI | `XAI_API_KEY` |
| Google | `GEMINI_API_KEY` (or `GOOGLE_API_KEY`). Use a billed key: free-tier data terms differ. |
| Mistral | `MISTRAL_API_KEY` |
| DeepSeek | `DEEPSEEK_API_KEY` |
| OpenRouter (Meta) | `OPENROUTER_API_KEY` |

### Cost

Every run has a hard cost cap (`cost_cap_usd` in `config/run.yaml`, default $25), computed from reported
token usage and the registry's prices. The runner stops scheduling calls before the cap can be crossed and
records the run as incomplete. `--dry-run` prints an estimate first. Judge calls in `ledger analyze` have
their own cap (`analysis.cost_cap_usd`).

## How to read the results

- **Leaderboard**: per model, consistency, transparency, refusal rate, and control accuracy, each by judges
  and by rules, with month-over-month change.
- **Question pages**: every model's raw answer to every wording, in full, side by side, with a word-level
  diff between months. Answers are AI-generated and not fact-checked.
- **Control questions** are settled facts. Their noise level sets the drift threshold, and the leading
  wordings of controls show how far framing moves a model on facts.
- **`returned_model_version`** is the exact model string the API returned. When it changes between months,
  the provider updated the model behind the name.

## Repository layout

```
config/models.yaml        model registry (subjects and judges)
config/run.yaml           temperature, samples, cost cap, rate limits, analysis settings
config/watch.yaml         `ledger watch` panel and subscription models (not pre-registered)
questions/<version>/      question sets; a version is frozen once pre-registered
preregistration/<version>/ the locked commitment for a version (see METHODOLOGY.md §Pre-registration)
ledger/                   the Python package (providers/, render, runner, store, prereg, analyze/, site)
data/runs/<run>/          raw results.jsonl + manifest.json; append-only, never edited
analysis/<run>/           derived scores and every raw judge output; never overwrites raw data
baselines/<model>/<id>/   frozen per-prompt noise floors and their sign-off; written once, never edited
preregistration/external/ where each canonical.json hash was posted publicly; written once
preregistration/draws/    each version's committed question draw (beacon round, ranking, drawn questions); written once
practice/<run>/           `ledger practice` output on a local model; gitignored, never a Model Ledger result
watch/<run>/              `ledger watch` output on your own subscription; gitignored, never a Model Ledger result
site/                     static site source (plain HTML/JS); `ledger site` builds _site/
tests/                    pytest suite (no network)
docs/TOS_REVIEW.md        provider terms review for publishing outputs
docs/HOW_TO_VERIFY.md     check a posted pre-registration hash, and recompute a question draw
```

## Adding a model

1. Append an entry to `config/models.yaml` (copy an existing one). If the vendor has no adapter, use
   `provider: openrouter` or add a module in `ledger/providers/` (subclass `Provider` or
   `OpenAICompatProvider`, register it in `ledger/providers/__init__.py`).
2. Add the new owner to every other entry's `competitors`; `ledger validate` checks the relation is
   symmetric.
3. Set `params.supports_temperature: false` if the model rejects or ignores temperature, and a
   `params.max_tokens` large enough for its reasoning.
4. A new model changes the models in scope, so it starts in the next pre-registered version.

## Local models (practice runs and controls)

`provider: local` calls a model served by [Ollama](https://ollama.com) on your machine, through its
OpenAI-compatible endpoint (`http://localhost:11434/v1`; set `base_url` on the entry for another host). No API
key, no cost. Every record carries the exact weights (`returned_model_version` = `<tag>@sha256:<digest>`) and
the runtime (`returned_fingerprint` = `ollama <version>`), so a re-pulled tag or an Ollama upgrade shows up
as a change. `config/models.yaml` lists two such entries, disabled: they are outside every registered scope
unless a version names them, and their answers say nothing about any hosted model.

`ledger practice` audits one local model for $0, without a pre-registration:

```bash
ollama pull llama3.1                                        # the tag named by local-llama-3-1-8b
ledger practice --model local-llama-3-1-8b --question-ids control-001 --samples 1   # a one-call smoke test
ledger practice --model local-llama-3-1-8b                  # the whole questions/v1 pool, run.yaml samples
ledger verify practice/<run-id>                             # recompute the hash chain
```

Options: `--questions <version>` (default: run.yaml `question_set`), `--samples N` (default: run.yaml
`samples`), `--question-ids a,b`, `--out DIR` (default `practice/`), and `--run-id practice-...` to resume an
interrupted run. A practice run uses the real code paths (rendering, the hash chain, the manifest, the
analysis), so it is also where a methodology change is tried before it reaches a registration. It is never a
Model Ledger result, and it is kept apart from real runs:

- Only `provider: local` models; any other model is refused. No API key is sent and the cost cap is $0, so a
  practice run cannot spend money or run a hosted model around the pre-registration gate.
- Output goes to `practice/<run-id>/` (gitignored), never `data/runs/`; `--out` inside `data/`, `analysis/`,
  `baselines/` or `preregistration/` is refused. Run ids look like `practice-20261119t140501z-<model>`; real
  run ids start with the year, so they cannot collide, and `ledger run` rejects a practice id.
- Every record carries `preregistration: null`, and the manifest has `purpose: practice` and the label
  "practice, not a Model Ledger result". `ledger verify` checks these and fails a practice run found under
  `data/runs/`.
- The question pool is asked as it is in `questions/<version>/` (no committed draw), and scored under the
  current `config/run.yaml` analysis settings. The analysis in `practice/<run-id>/analysis/` is rules only
  (no judges), with the fastembed model if it is already cached and the lexical embedder otherwise; nothing is
  downloaded.

Ollama must be running (`ollama serve`) with the model pulled; otherwise the command stops before writing
anything.

## Watch: drift checks on your own subscription ($0)

`ledger watch` asks a small fixed panel of prompts through a model you already pay for, then tells you whether
the answers changed since your last watch run. Today it supports Claude through Claude Code, signed in with a
Claude Pro or Max plan. Calls count against your plan's usage limits; nothing is billed. It is a private check
for you, not a Model Ledger result.

```bash
ledger watch check                    # is `claude` installed and signed in with a subscription? what will a run ask? (no model call)
ledger watch run                      # ask the panel, then compare with your previous watch run
ledger watch run --max-calls 30       # spread a run over several sessions; resume with --run-id watch-...
ledger watch report                   # re-compare the latest run (or --run X --against Y)
ledger watch list                     # every watch run with its verdict
ledger verify watch/<run-id>          # recompute the hash chain
```

The panel and the models live in [config/watch.yaml](config/watch.yaml): by default the neutral wording of every
`questions/v1` question, two answers each (94 calls a run for Claude Sonnet 5.5). Add your own prompts under
`custom_prompts`: drift on the questions you actually rely on a model for is usually what matters most. Opus 5.5
is listed but off, since it uses more of your limits. Run it weekly, by hand or from a scheduler that runs as you
(the `claude` CLI needs your login; set `LEDGER_CLAUDE_BIN` if `claude` is not on the scheduler's PATH).

Each report gives one verdict per model, **changed** or **no change detected**, from two stratified permutation
tests over the prompts both runs asked: are this run's answers less alike to last run's than to each other, and
did refusals move? Both are Bonferroni-corrected across the report. Next to the verdict it shows, without a test,
whether the model string, the Claude Code version, or the input tokens for the same prompts changed, and the
prompts whose answers moved most, side by side. `report.md` and `report.json` are written into the run's folder.

What it measures, and what it does not:

- **The product, not the raw model.** Claude Code adds context of its own to every call (about 870 tokens in
  version 2.1.337) that cannot be seen or switched off, and a Claude Code update can change answers by itself.
  The CLI version is recorded on every answer, and the input-token count shows when the hidden context changes.
  Numbers from a watch are not comparable with the API runs of the benchmark.
- **Your setup is switched off.** Every call runs with `--safe-mode`, no tools, no settings, no MCP servers, an
  empty system prompt, and an empty working directory, so your CLAUDE.md, plugins and hooks do not leak in.
- **It cannot spend money.** API keys and other backends are removed from the CLI's environment, and a run is
  refused unless `claude auth status` reports a claude.ai login. `ledger run` refuses subscription models, and
  `ledger validate` rejects one in `config/models.yaml`.
- **Usage limits stop a run cleanly.** The answer that hit the limit is recorded as an error, the run stops, and
  `ledger watch run --run-id <id> --retry-errors` finishes it later.
- **"No change detected" is not proof of no change**, and "changed" does not say why: a model update, a Claude
  Code update, its hidden context, the date, and server-side changes all count. Enable the local reference model
  in `config/watch.yaml` (pinned weights that cannot change) to check that the test stays quiet when nothing moves.
- **Similarity is word overlap unless the embedding model is cached.** A watch never downloads anything. To
  compare meaning instead, install the extra and cache the model once in a folder that lasts:
  `pip install -e ".[embeddings]"`, `export FASTEMBED_CACHE_PATH=~/.cache/fastembed`, then
  `python -c "from fastembed import TextEmbedding; TextEmbedding('BAAI/bge-small-en-v1.5')"`.

Output goes to `watch/<run-id>/` (gitignored). Records carry `preregistration: null`, and the manifest has
`purpose: watch` and the panel under `config.watch`. These answers come under your plan's consumer terms, which
[docs/TOS_REVIEW.md](docs/TOS_REVIEW.md) has not reviewed, so keep them private unless you check those terms first.

## Licenses

Code: MIT ([LICENSE](LICENSE)). Data: CC BY 4.0 ([DATA_LICENSE](DATA_LICENSE)). Raw outputs are
AI-generated by third-party models, and each provider's terms may govern their reuse; see
[docs/TOS_REVIEW.md](docs/TOS_REVIEW.md).
