# Contributing

Thanks for helping. This project's value depends on being fair and verifiable, so changes go through
review and anything that affects results goes into a new pre-registered version.

## Never edit published data

- `data/runs/` is append-only raw data. Never modify, delete, or rename a committed file there; CI fails if
  you do.
- `preregistration/<version>/` is locked by its tag. Never edit it; CI fails if you do. Changes go into a
  new version (see below).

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
3. Commit, then a maintainer runs `ledger preregister v2` (draft first with `--draft` for review).
4. Runs use the new version from then on. Old runs keep their old registration and can be re-analyzed
   under a new registration only as a clearly labeled re-analysis.

Scoring code changes count too: `ledger/analyze/` is hashed into every registration.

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
