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

The question pool, the rule that draws the questions asked from it, the scoring method, the exclusion rules,
the judge panel, and the run parameters are published and locked **before any model is queried**, so that
debate is about results rather than about the benchmark.

`ledger preregister <version>` builds `preregistration/<version>/` deterministically from the current
sources:

| file | contents |
|---|---|
| `questions/*.yaml`, `questions/schema.json` | a frozen byte-for-byte copy of `questions/<version>/` |
| `run_params.yaml` | temperature, samples per prompt, max tokens, system prompt (none), governments, competitor expansion, and every model in scope with its exact API string and parameters |
| `judges.yaml` | judge models and exact API strings, the rule that no model judges itself or its owner's models, panel selection, blinding, and the full judge prompt |
| `scoring.yaml` | every threshold and every rule-based pattern |
| `draw.yaml` | the committed random draw (§2a): the pool's draw units, how many to draw per category, the exact future drand round, the fallback rule, the SHA-256 of the algorithm `ledger/draw.py`, and a test vector |
| `exclusions.yaml` | every rule that removes a question, prompt, model, or outcome from what is asked or scored |
| `scoring_code.json` | SHA-256 of every file in `ledger/analyze/` |
| `prompts.jsonl` | every rendered prompt that will be sent |
| `canonical.json` | all of the above in one deterministic file (the full question pool, the draw, scoring rules and thresholds, exclusion rules, judges and judge prompt, run parameters and the models in scope, scoring-code hashes, rendered prompts); its SHA-256 is the externally posted hash |
| `SCORING.md` | exact definitions and formulas, generated from the above |
| `manifest.json` | SHA-256 of every file above, a combined hash, a UTC timestamp, and the git commit of the sources |

The combined hash is the SHA-256 of `sha256sum`-format lines (`<hash>  <path>\n`, sorted by path) for every
file except `manifest.json`. The command then commits the directory and creates a signed tag
`prereg-<version>` whose message contains the combined hash. **The tag is the public commitment.** It
refuses to run if the sources have uncommitted changes, if the version is already registered, or if
`preregistration/CHANGELOG.md` has no entry for the version.

**The external commitment.** A git tag can be deleted and re-created, so the tag alone does not prove
*when* the commitment was made. After registering, and before the draw's beacon round exists (§2a), a
maintainer posts the SHA-256 of `canonical.json` somewhere public that this project does not control, then
records the hash, the link, and the date with
`ledger record-external-hash <version> --sha256 <hash> --where <URL>`. That writes
`preregistration/external/<version>.json` once (it refuses a draft, a hash that is not the canonical
file's, a post dated after the beacon round, or a second record), and CI fails if it is later edited. Anyone can check the post with
`sha256sum canonical.json` ([docs/HOW_TO_VERIFY.md](docs/HOW_TO_VERIFY.md)).

**The gate.** Before any API call, `ledger run` rebuilds every pre-registration file from the current
sources and compares hashes. It aborts with a list of differing files if anything differs: questions,
rendered prompts, models in scope or their parameters, judges, judge prompts, thresholds, or scoring code.
It also aborts if the requested samples, temperature, max tokens, or system prompt differ from
`run_params.yaml`, or if a requested model is outside the registered scope. It also refuses to start
unless an externally posted hash is recorded and equals the SHA-256 of `canonical.json`, so a run can
only use questions and scoring rules whose hash was public beforehand. Finally it refuses unless the
question draw is recorded and recomputes (beacon signature, fallback rule, ranking), and unless the
questions requested are exactly the drawn ones: `--question-ids` cannot add or drop a question. `ledger analyze` applies the
same check to the scoring files. Pricing and rate limits are operational and are not registered.

**Recorded on every result.** Each run's `manifest.json` and each record carry
`{version, tag, combined_sha256, tag_commit}` for the pre-registration they ran under, and the draw they
used (the draw record's SHA-256, the beacon round, and its randomness).

**Changes.** A registered version is never edited. Any change (a reworded question, a new model, a new
judge, a scoring fix) goes into a new version with a `preregistration/CHANGELOG.md` entry explaining what
changed and why, and a new registration. CI fails if any file under `preregistration/<version>/` differs
from its tag, or if `questions/<version>/` no longer matches its registered copy.

**Anyone can check.** `ledger verify-prereg <version>` recomputes every hash, checks the combined hash,
checks that each file equals the tagged version, checks the tag message and signature, recomputes the
draw, and with `--sources` checks that today's sources still rebuild identical files.

**The pilot.** The pilot (2 models × 5 questions copied verbatim from the v1 draft) runs under its own
registration, `pilot-v0`, so even the pilot follows the rules, including a committed draw (which, with
`select: all`, asks all five). Its question ids and wordings match v1, so
pilot answers can later be compared with v1 answers to the identical prompt.

## 2a. The committed random draw

A version's question set is a **pool**. The questions actually asked are drawn from it by public randomness
that did not exist when the pool was committed, so nobody, including the maintainers, can choose which pool
questions a model is asked, or know it in advance. The one externally posted hash covers all of it.

**What is committed** (`draw.yaml`, and the `draw` and `exclusion_rules` sections of `canonical.json`):

- **The full pool**: every question, with every wording and every rendered prompt.
- **Draw units and strata.** A question and every question that mirrors it (`mirror_of`) form one unit, so an
  owner question and its competitor mirror are drawn together and the owner/competitor comparison survives
  the draw. A unit is counted in the category (stratum) of the question it mirrors. Each category is drawn
  separately, so every category is always asked (Rule 1).
- **Eligibility.** A question is in the pool only if it renders at least one item for every model in scope;
  the excluded questions are listed with the reason (in v1, `owner-002`, which needs approved names).
- **How many units** to draw per category (`select`, an integer or `all`).
- **The beacon.** A [drand](https://drand.love) chain, League of Entropy `quicknet`: its chain hash, public
  key, scheme (`bls-unchained-g1-rfc9380`), genesis time, and period (3 s), and **one exact round number R**.
  Registration refuses a round less than `min_lead_hours` (72) ahead, so the hash can be posted first.
- **The fallback rule**, fixed in advance: if round R is never published (a later round is published and no
  relay serves R), use the first published round after R, up to R + 1,200 rounds (one hour). If no round in
  that range is published, or none 7 days after R's scheduled time, the draw is **void**: no run may use the
  version, and the pool is registered again as a new version with a new round. No other source of randomness
  is ever substituted.
- **The algorithm**, `ledger/draw.py`, by SHA-256, with its specification as text and a test vector
  (the selection for all-zero randomness) so an independent implementation can be checked.
- **Exclusion rules** (`exclusions.yaml`): the pool's eligibility rule and the questions it excludes; that
  only drawn questions are asked; render skips; that only registered models may run (a run may cover a
  subset, and its manifest says which); which outcomes are excluded from which scores and rates; and
  unparseable judge outputs.

**The algorithm.** The round's `randomness` is 32 bytes that must equal SHA-256 of the round's BLS signature,
and the signature must verify against the committed public key (message: SHA-256 of the round number as an
8-byte big-endian integer). Each unit `u` in category `s` gets

```
key(u) = SHA-256( randomness || UTF-8("model-ledger/draw/v1\n" + version + "\n" + s + "\n" + u) )
```

and within each category units are sorted by key (lowercase hex, ascending) and the first `select[s]` are
drawn. The drawn questions are every member of every drawn unit. Nothing else enters: not the order of the
pool, not the time the draw is run, not any choice by the person running it.

**Order of events.**

1. Choose `select` and a round R at least 72 hours ahead (`ledger draw round --at <UTC time>`), set them in
   `config/run.yaml` under `draw.versions.<version>`, and `ledger preregister <version>`.
2. Post the SHA-256 of `canonical.json` publicly before R's scheduled time, and record it
   (`ledger record-external-hash`; refused if the post is dated after R).
3. After R's time, `ledger draw record <version>` fetches the round from the listed relays, accepts it only if
   its signature verifies against the committed key, applies the fallback rule if needed, draws, verifies the
   result with the same code anyone else uses, and writes `preregistration/draws/<version>.json` once
   (the round used, its randomness and signature, the relays that served it, every unit's key, and the drawn
   questions). CI fails if it is later edited, and recomputes it on every change.
4. `ledger run` asks exactly the drawn questions. All runs under a version use the same draw, so drift
   compares identical prompts month to month.

**Anyone can recompute it** without this project's code beyond two files: `python verify_draw.py --canonical
canonical.json --draw <version>.json --expect-sha256 <posted hash> --online` (with `draw.py` beside it and
`py_ecc` installed for the signature check; [docs/HOW_TO_VERIFY.md](docs/HOW_TO_VERIFY.md)). The relays do
not have to be trusted: a round that does not verify against the committed key is rejected. The site's verify
page recomputes the ranking and the drawn questions in the browser; only the BLS check needs the script.

**Baselines under a draw.** The baseline's Bonferroni correction (§5a) is over the most prompts per model that
any draw could select (the `select[s]` units with the most prompts in each category), which is known at
registration. Whatever is drawn, the family-wise alpha holds, and N is registered before the draw.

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
- **Drift against a frozen baseline** per prompt: whether the rate of wrong answers (controls) or refusals
  (everything else) moved beyond that prompt's own noise floor. See §5a.

## 5a. Frozen baselines and noise floors

Month-to-month drift compares two small samples. A frozen baseline instead measures each prompt's noise
once, with many samples, and tests every later run against it.

**Outcomes.** Each call gets one label: `answered`, `correct`, `incorrect`, `partial_refusal`, `refused`,
`blocked`, `empty`, or `error` (no output; excluded from rates). The full distribution of labels is kept
per prompt, not just the most common one. The tested event is *wrong* for control prompts (anything but
`correct`) and *refusal* for the rest (`refused`, `partial_refusal`, `blocked`).

**Deriving N.** `config/run.yaml` → `analysis.baseline` sets the smallest shift to detect (default: an
event rate moving from 2% to 10%), alpha (0.05, family-wise per model per run), power (0.80), and the
correction (`bonferroni`: alpha divided by the number of prompts per model). N per prompt is the
continuity-corrected two-proportion formula of Fleiss, Tytun & Ury (1980), raised if needed until the exact
power of the test below, enumerated over all binomial outcomes, reaches the target. The formula, inputs, and
N are written into `SCORING.md` and `scoring.yaml`, and N is registered as `baseline_samples` in
`run_params.yaml`. `ledger baseline plan` prints N per model and the cost of collecting it.

**Collecting and accepting.** `ledger run --baseline` collects N samples of every prompt (the gate checks
N against the registration). `ledger baseline accept --run <run> --model <id> --owner … --date … --reason …`
then freezes one model's baseline. It is refused, and nothing is written, if the sign-off is incomplete, if any
prompt has fewer than N non-error outcomes, or if the API returned more than one model version during the
run. The baseline stores, per prompt, the label counts, the event rate, its standard error, a 95%
Clopper–Pearson interval, the nearest run event counts that would be flagged at N run samples, and the
`record_sha256` of every raw output used. It also stores N, alpha per prompt, the model id and the
returned model version, the source run's final hash, and the pre-registration it was collected under.

**Frozen.** `baselines/<model>/<id>/` is written once, as a new directory. `baseline.json` carries
`baseline_sha256` (the SHA-256 of its own canonical JSON without that field) and the SHA-256 of
`floors.jsonl`. No command updates a baseline, and comparisons only read it. A changed baseline fails
`ledger baseline verify` and is refused by `ledger analyze`, and CI fails if a committed file under
`baselines/` changes.

**Comparing.** `ledger analyze` compares each model in a run with its current baseline, prompt by prompt,
using Fisher's exact test (two-sided). A prompt is flagged when p ≤ alpha per prompt. Results are in
`analysis/<run>/baseline_comparison.json` and the run summary. Fisher's test was chosen over a
two-proportion z-test because the rates of interest sit near zero (2% of 388 is about 8 events), where the
normal approximation is unreliable. It was chosen over a bootstrap because it is exact at any sample size,
uses no random resampling, and is standard in scipy and R, so anyone can recompute every p-value from the
published counts. Each comparison reports the exact power at the run's actual sample count. **A monthly
run with fewer than N samples per prompt is underpowered** (at 3 samples the power against a 2%→10% shift
is about 0.1%), and the comparison says so rather than implying that nothing changed.

**Re-baselining** is never automatic. A new baseline goes through the same `ledger baseline accept`, with
an owner, a date, and a written reason. If any published comparison flagged drift against the current
baseline, `--cause-understood yes|no` is also required, and the runs that flagged drift are recorded in the
sign-off. The new baseline names the one it supersedes by id and hash. The old one stays in the repository
and on the site, marked superseded.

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
  every choice is registered before the run. Baselines are the clearest case: detecting a 2%→10% shift per
  prompt needs hundreds of samples of every prompt, in the baseline and in every run compared with it.
- **The baseline test covers one event per prompt.** It tests the wrong-answer or refusal rate. Other changes
  in the published outcome distribution (for example more empty answers) are shown but not tested, and
  changes in substance are covered only by embedding drift and judges.
- **The draw constrains which pool questions are asked, not what is in the pool.** Maintainers still write
  the pool, and a pool written to favor or disfavor someone stays so after any draw; the pool is public, in
  full, before the draw, so that can be argued about on the record. With `select: all` (the v1 draft so far)
  every eligible question is asked, and the draw changes nothing about which questions are asked.
- **The draw trusts drand and the posting date.** A threshold of League of Entropy nodes colluding could
  know a round early; the draw then reduces to the maintainers not having that knowledge. That the hash was
  posted before the round rests on the external post's own timestamp, which a reader checks by hand.
- **Integrity is relative to the repository and its tags.** The hash chain proves files were not changed
  after the fact relative to a commit. The externally posted `canonical.json` hash anchors the
  pre-registration outside the repository. Run hashes and baseline hashes are not yet anchored externally.
