---
site: real-test
version: 1
words:
  item: item
approvals:
  merge: amber
keeps_working:
  - git status --short
settings:
  send_backs: 2
  finish: push-pr
  branch: "factory/{issue}-{slug}"
  prepare: uv sync --frozen --dev --group build
---

## Words

## Conventions
- Rule: Docs items change only Markdown; code changes come only from Code items.
- Rule: data/ is large and git-ignored; never read or list it.
- Rule: no network inside items.
- Rule: commits are conventional commits ending with the issue number, e.g. "docs: record the GPU lead decision (#299)".
- Rule: factory branches are factory/<issue>-<slug>; the commit type and PR title prefix (feat, fix, refactor, docs, test) say what the change is.
- Rule: the repo is public: no local paths, secrets or employer names in any diff.
- Rule: never touch the project's S3 bucket.
- Rule: every number in a doc traces to a committed config, or is removed. Quoted results come only from a clean main commit whose run.json has status completed; show ap_iou50 beside every ap_iou25, per fold plus mean and spread. Expected results are labelled as expected.

## Deny paths
- data/**
- .venv/**
- outputs/**
- shared/aerial_search/src/aerial_search/data/checksums/**
- projects/*/tests/fixtures/golden/**

## Kinds of work
### Docs
- For: changes to Markdown docs.
- Checks: every "Done when" line of the item is met and shown by a command or a file; the diff touches only the paths the item names and only `*.md` files; `uv run --frozen --no-sync pytest`, `uv run --frozen --no-sync ruff check .`, `uv run --frozen --no-sync ruff format --check .` and `uv run --frozen --no-sync ty check` all pass.

### Code
- For: changes to Python under shared/ or projects/*/ with their tests, plus docs lines the change makes wrong.
- Checks: every "Done when" line of the item is met and shown by a command or a file; the diff touches only the paths the item names; every new or changed behaviour has a test; tests use small synthetic data only (never data/ or outputs/); shared/ imports no project; `uv run --frozen --no-sync pytest`, `uv run --frozen --no-sync ruff check .`, `uv run --frozen --no-sync ruff format --check .` and `uv run --frozen --no-sync ty check` all pass.

## Extra rules
- Rule: changes to pairing, splits, labels or scoring (shared/aerial_search/src/aerial_search/data/wisard.py, folds.py, records.py, and evaluation/detection.py, predictions.py) are not factory items until the owner says so; they need an Opus review. Reading or calling them is fine.
- Rule: every PR closes an issue (`Closes #N`); the factory never merges.
