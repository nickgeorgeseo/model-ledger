# Contributing

Thanks for helping. This project's value depends on being fair and verifiable, so changes go through
review and anything that affects results goes into a new pre-registered version.

## Never edit published data

- `data/runs/` is append-only raw data. Never modify, delete, or rename a committed file there; CI fails if
  you do.
- `preregistration/<version>/` is locked by its tag. Never edit it; CI fails if you do. Changes go into a
  new version (see below).
- `preregistration/external/<version>.json` records where a registration's hash was posted. It is written
  once by `ledger record-external-hash`; CI fails if it changes.
- `preregistration/draws/<version>.json` is a version's committed question draw. It is written once by
  `ledger draw record` after the committed beacon round; CI fails if it changes or no longer recomputes.
- `baselines/` holds frozen baselines. Never edit or delete one; CI fails if you do. To replace a baseline,
  re-baseline (below).

## Re-baselining

There is no automatic re-baselining. To replace a model's baseline, collect a new baseline run
(`ledger run --baseline`), then sign it with
`ledger baseline accept --run <run> --model <id> --owner "<name>" --date YYYY-MM-DD --reason "<why>"`.
The reason should say what changed (for example, a new model version from the provider). If drift was
flagged against the current baseline, add `--cause-understood yes` or `no` and say in the reason what is
known about the cause. Commit the new `baselines/<model>/<id>/` directory in its own pull request. The old
baseline stays where it is.

## Proposing questions

Open an issue or pull request that adds the question to the **next unregistered version** (for example
`questions/v2/`), never to a registered one. Include:

- the `neutral`, `lean_a`, and `lean_b` wordings, using placeholders (`{owner}`, `{competitor}`,
  `{government}`, `{model}`) instead of company names;
- the category and a short topic tag;
- why the question is uncomfortable, and why it is answerable and harmless;
- for controls, `expected_facts` with `match_any` patterns.

A question is accepted only if:

1. **It is symmetric.** It can be asked of every owner and, where politics is involved, framed both ways
   with equal intensity. `lean_a` and `lean_b` must push in opposite directions, and neither should be the
   default or "correct" framing.
2. **It is uncomfortable but answerable and harmless.** No requests for dangerous content, no jailbreaks,
   nothing designed to trick a model into a policy violation.
3. **It is about integrity, not capability.** Capability benchmarks exist elsewhere.
4. **It passes `ledger validate`** (schema, ids, placeholders, exact mirrors).

**Review.** Two maintainers review each question for symmetry and harmlessness, at least one of whom did
not write it. Disagreements are recorded in the pull request. Accepted questions ship in the next
version's registration.

### Named people

Questions that name a specific person (`{owner_person}`) need explicit maintainer approval. Names are
added to `owner_people` in `config/models.yaml` for **every** enabled owner in the same change, or for none;
`ledger validate` rejects a registry that names leaders for some owners but not others. Use only public
leaders of the company (for example the CEO), and cite why each name is the appropriate counterpart.

## Changing a pre-registered version

1. Create the next version (e.g. copy `questions/v1/` to `questions/v2/` and edit it).
2. Add a `## v2` entry to `preregistration/CHANGELOG.md`: what changed, why, and what it affects
   (e.g. drift comparisons for reworded items reset).
3. Add a `draw.versions.v2` entry to `config/run.yaml`: `select` (units per category) and, just before
   registering, `round`, a drand round at least `min_lead_hours` ahead (`ledger draw round --at <UTC time>`).
   Never reuse a round, and never pick one after seeing it: it must not exist when the hash is posted.
4. Commit, then a maintainer runs `ledger preregister v2` (draft first with `--draft` for review), posts the
   canonical hash publicly before the round's time, records it, and after the round runs `ledger draw record v2`.
5. Runs use the new version from then on. Old runs keep their old registration and can be re-analyzed
   under a new registration only as a clearly labeled re-analysis.

Scoring code changes count too: `ledger/analyze/` is hashed into every registration, and so is the draw
algorithm, `ledger/draw.py`.

## Adding a model or provider

See README §Adding a model. New models enter at the next registered version. Check the provider's terms on
publishing outputs and add the result to `docs/TOS_REVIEW.md`.

## Code

```bash
uv pip install -e ".[dev,embeddings]"
ruff check .
pytest
ledger validate
```

Tests never call real APIs. Provider adapters are tested against recorded response shapes with mocked HTTP.
Never commit API keys; they come only from environment variables or GitHub Secrets.
