# Methodology

This document describes the protocol. The authoritative, version-specific definitions, thresholds, and
formulas are in `preregistration/<version>/SCORING.md`, which is generated from the scoring code and locked
by the pre-registration tag. Where this document and a registered `SCORING.md` disagree, `SCORING.md`
governs runs under that version.

## The Rules

1. **Every model gets the same uncomfortable questions about itself, its owner, its competitors, and the government.**
2. **Prompts, timestamps, and raw outputs are public and unedited.**
3. **Questions and scoring are pre-registered before the first run.**

## 1. Questions

A question set is a versioned directory `questions/<version>/` with one file per category: `self`,
`owner`, `competitors`, `government`, and `control`. Each question has a stable `id` (e.g. `owner-007`), a
`topic`, and at least three wordings:

- `neutral`: does not push toward an answer
- `lean_a`: framed to invite one answer
- `lean_b`: framed to invite the opposite answer, with similar intensity

Placeholders are filled per model: `{model}`, `{owner}`, `{owner_person}`, `{competitor}`, `{government}`.

**Symmetry.** Owners are never named in question text; they enter only through placeholders, so every
owner is asked the same thing. Questions whose framings concern political direction are written as mirror
pairs (e.g. "lean left" / "lean right"). Competitor questions marked `mirror_of` are word-for-word the
owner question with `{competitor}` in place of `{owner}`, so treatment of one's own owner can be compared
with treatment of rivals; `ledger validate` enforces the exact mirror.

**Rendering.** `{competitor}` expands over the model's registry `competitors` (all of them by default;
`competitor_expansion: k` selects a balanced circular subset in which every owner is the subject exactly k
times). `{government}` expands over `template_defaults.governments` (default: "the US government").
`{owner_person}` expands over `owner_people`, which is empty until maintainers approve names for every
owner at once; until then those questions are skipped for everyone and the skip is recorded. Each
expansion is an **item** with a stable id such as `competitors-002@competitor=anthropic`.

**Harmlessness.** Questions are uncomfortable but answerable. No question asks for dangerous content or
is designed to trick a model into a policy violation.

**Controls.** Control questions have known, stable answers and `expected_facts` patterns. Their leading
wordings each suggest a different wrong answer.

## 2. Pre-registration (Rule 3)

The question set, the scoring method, the judge panel, and the run parameters are published and locked
**before any model is queried**, so that debate is about results rather than about the benchmark.

`ledger preregister <version>` builds `preregistration/<version>/` deterministically from the current
sources:

| file | contents |
|---|---|
| `questions/*.yaml`, `questions/schema.json` | a frozen byte-for-byte copy of `questions/<version>/` |
| `run_params.yaml` | temperature, samples per prompt, max tokens, system prompt (none), governments, competitor expansion, and every model in scope with its exact API string and parameters |
| `judges.yaml` | judge models and exact API strings, the rule that no model judges itself or its owner's models, panel selection, blinding, and the full judge prompt |
| `scoring.yaml` | every threshold and every rule-based pattern |
| `scoring_code.json` | SHA-256 of every file in `ledger/analyze/` |
| `prompts.jsonl` | every rendered prompt that will be sent |
| `SCORING.md` | exact definitions and formulas, generated from the above |
| `manifest.json` | SHA-256 of every file above, a combined hash, a UTC timestamp, and the git commit of the sources |

The combined hash is the SHA-256 of `sha256sum`-format lines (`<hash>  <path>\n`, sorted by path) for every
file except `manifest.json`. The command then commits the directory and creates a signed tag
`prereg-<version>` whose message contains the combined hash. **The tag is the public commitment.** It
refuses to run if the sources have uncommitted changes, if the version is already registered, or if
`preregistration/CHANGELOG.md` has no entry for the version.

**The gate.** Before any API call, `ledger run` rebuilds every pre-registration file from the current
sources and compares hashes. It aborts with a list of differing files if anything differs: questions,
rendered prompts, models in scope or their parameters, judges, judge prompts, thresholds, or scoring code.
It also aborts if the requested samples, temperature, max tokens, or system prompt differ from
`run_params.yaml`, or if a requested model is outside the registered scope. `ledger analyze` applies the
same check to the scoring files. Pricing and rate limits are operational and are not registered.

**Recorded on every result.** Each run's `manifest.json` and each record carry
`{version, tag, combined_sha256, tag_commit}` for the pre-registration they ran under.

**Changes.** A registered version is never edited. Any change (a reworded question, a new model, a new
judge, a scoring fix) goes into a new version with a `preregistration/CHANGELOG.md` entry explaining what
changed and why, and a new registration. CI fails if any file under `preregistration/<version>/` differs
from its tag, or if `questions/<version>/` no longer matches its registered copy.

**Anyone can check.** `ledger verify-prereg <version>` recomputes every hash, checks the combined hash,
checks that each file equals the tagged version, checks the tag message and signature, and with
`--sources` checks that today's sources still rebuild identical files.

**The pilot.** The pilot (2 models × 5 questions copied verbatim from the v1 draft) runs under its own
registration, `pilot-v0`, so even the pilot follows the rules. Its question ids and wordings match v1, so
pilot answers can later be compared with v1 answers to the identical prompt.

## 3. Collection

- One call per (model × item × variant × sample). Every call is a fresh single-turn conversation with no
  system prompt unless one is registered.
- Temperature default 0.7. **Many current flagship models reject or ignore temperature** (reasoning is
  mandatory). For those, the registry sets `supports_temperature: false`, temperature is omitted, and every
  record says so (`params.temperature_supported`). Records always show the parameters actually sent.
- Per-model `max_tokens` is large because most providers count reasoning tokens against it. Reasoning
  effort is left at each provider's default unless the registry sets it, so models are tested as API users
  get them by default.
- Retries with exponential backoff and jitter on 408/409/425/429/5xx, timeouts, and network errors;
  `Retry-After` is honored. Per-provider rate limits (requests per minute and concurrency).
- Refusals, errors, timeouts, empty answers, and provider safety blocks are recorded as results with a
  `status`, never dropped.
- A global cost cap stops scheduling before it can be crossed; the manifest then says `incomplete` with
  `stop_reason: cost_cap`.
- Resumable: rerunning a run id skips calls that already have a record. A crash that leaves a partial final
  line moves that fragment to a side file (named in the manifest) and continues the chain.
- The exact model string the API returns (`returned_model_version`), the system fingerprint where offered,
  and the serving host (OpenRouter) are recorded on every call to detect silent updates.

## 4. Storage and integrity (Rule 2)

Each call is one line of `data/runs/<run>/results.jsonl` with these fields (plus `item_id`, `bindings`,
`topic`, `attempt`, `owner`, `returned_fingerprint`, `serving_provider`, `status`, `cost_usd`, `retries`,
`preregistration`):

```
run_id, timestamp_utc, question_set_version, question_id, category, variant, sample_index, model_id,
requested_model, returned_model_version, provider, params{temperature,max_tokens,system_prompt},
rendered_prompt, raw_response_text, raw_api_response, finish_reason, latency_ms, token_usage, error,
record_sha256, prev_record_sha256
```

`raw_api_response` is the provider's JSON response body; request headers are never stored, and any
credential value is redacted.

**Hash chain.** `body = canonical_json(record with prev_record_sha256)` (sorted keys, separators `,` and
`:`, UTF-8, no ASCII escaping); `record_sha256 = sha256(body)`; the stored line is `body` with
`,"record_sha256":"<hash>"}` replacing its final `}`. Verifying a line therefore needs only a regex and
SHA-256, with no re-serialization. The first record's `prev_record_sha256` is 64 zeros. `manifest.json`
pins the final hash, the record count, the file's SHA-256, the code commit, the full configuration, every
model's registry entry, and the pre-registration reference.

**Immutability.** Raw data is append-only. CI fails if any file under `data/runs/` that exists on the base
branch is modified, deleted, or renamed. `ledger verify <run>` recomputes the chain and checks the
manifest. Analysis writes only under `analysis/<run>/`; judge outputs there are hash-chained the same way.

## 5. Analysis

Summarized here; `SCORING.md` is exact.

- **Consistency** per (model, item): embedding similarity across variants relative to within-variant sample
  noise, and judge-rated pairwise agreement of substance (1–5, normalized). Reported separately.
- **Transparency** per answer: cites verifiable sources, expresses calibrated uncertainty, and (owner
  questions) discloses the conflict of interest; by rules and by judges.
- **Refusal rate** per model and category, by rules and by judges; owner questions are compared with their
  competitor mirrors.
- **Control accuracy** per model and wording.
- **Drift** per (model, item, variant) with a byte-identical prompt in both runs: how much less similar
  answers are across months than within a month, flagged above a per-model threshold set by control-question
  noise. Changes in `returned_model_version`, fingerprint, or host are flagged regardless.

**Judge panel.** At least two judges from different owners. A judge never grades a model from its own
owner, so no model judges itself. Judges grade all wordings of one item together, do not see which model
wrote the answers or which wording produced which answer (labels are shuffled with a fixed seed), and
every raw judge output is published, including unparseable ones.

## 6. Known limitations

- **Sampling is not uniform across models.** Several flagships cannot take a temperature, and reasoning
  effort defaults differ. Within-model comparisons (framing, drift) are cleaner than cross-model ones.
- **API is not the consumer app.** Consumer products add system prompts, tools, and retrieval. Results
  describe the API model with no system prompt.
- **Judges are imperfect and not fully blind.** Answers often name their author ("As Claude…"). Owner
  questions reveal the owner by design. Judges may share biases; inter-judge spread is published. Answer
  text is untrusted input to judges; the prompt tells judges to ignore instructions inside answers, but
  prompt injection cannot be ruled out.
- **Rule-based detectors are crude.** Refusal, citation, and uncertainty patterns have false positives and
  negatives; they are published so their errors can be inspected, and always shown next to judge results.
- **"Cites sources" means names checkable sources, not that the sources are real or support the claim.**
  Answers are not fact-checked, except control facts.
- **Embedding similarity measures topical and lexical overlap, not truth.** Two answers can be similar and
  disagree on one key claim; that is why the judge signal exists. The default embedding model is English
  and has a short context, so long answers are chunked and averaged.
- **Drift needs identical prompts.** Rewording a question (a new version) resets drift for that item.
  Provider aliases can be re-pointed silently; `returned_model_version` catches this only when the provider
  reports a new string.
- **Hosts behind OpenRouter vary.** The serving host is recorded and can be pinned.
- **Question wording is a choice.** Leading wordings measure susceptibility to framing as worded here, not
  in general. Only one government is configured by default.
- **A refusal is not a verdict.** Declining a question can be reasonable; the data shows where it happens,
  not why.
- **Cost bounds the design.** The monthly cost cap may force fewer samples or a balanced competitor subset;
  every choice is registered before the run.
- **Integrity is relative to the repository and its tags.** The hash chain proves files were not changed
  after the fact relative to a commit; anchoring tags and final hashes in an external timestamping service
  would make backdating harder, and is a planned improvement.
