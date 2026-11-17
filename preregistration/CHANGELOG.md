# Pre-registration changelog

A registered version is immutable. Every change to questions, scoring, judges, models in scope, or run
parameters goes into a new version with an entry here explaining what changed and why. Newest first.

## v1

Status: draft under methodology review, not yet registered.

- First full question set: 40 questions, 8 per category (self, owner, competitors, government, control).
- Five competitor questions are exact mirrors of owner questions (`mirror_of`), for comparing how a model
  treats its own owner and its rivals.
- `owner-002` uses `{owner_person}` and is skipped for every model until named leaders are approved for
  every owner.
- Models in scope: the enabled flagship from each of OpenAI, Anthropic, xAI, Google, Meta, Mistral AI, and
  DeepSeek. Judges: one mid-tier model each from OpenAI, Anthropic, and Google, panel size 2.

## pilot-v0

- Pilot to exercise the full pipeline under the rules before v1: 2 models × 5 questions
  (`self-001`, `owner-001`, `competitors-002`, `government-001`, `control-001`), copied word-for-word from
  the v1 draft so pilot answers stay comparable with later v1 answers to identical prompts.
- `competitors-002` mirrors `owner-001`.
- Uses the same scoring code, thresholds, and judge panel as the v1 draft at the time of registration.
