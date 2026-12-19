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
  finish: local-merge
---

## Words

## Conventions
- Rule: these items are docs only; never change code under shared/ or projects/*/src/.
- Rule: data/ is large and git-ignored; never read or list it.
- Rule: no network inside items.
- Rule: commits are conventional commits ending with the issue number, e.g. "docs: record the GPU lead decision (#299)".
- Rule: branches are feat/<issue>-<slug> or docs/<issue>-<slug>.
- Rule: the repo is public: no local paths, secrets or employer names in any diff.
- Rule: never touch the project's S3 bucket.
- Rule: every number in a doc traces to a committed config, or is removed. Quoted results come only from a clean main commit whose run.json has status completed; show ap_iou50 beside every ap_iou25, per fold plus mean and spread. Expected results are labelled as expected.

## Deny paths
- data/**
- shared/**/src/**
- projects/*/src/**
- .venv/**
- outputs/**
- projects/*/tests/fixtures/golden/**

## Kinds of work
### Docs
- For: changes to Markdown docs.
- Checks: every "Done when" line of the item is met and shown by a command or a file; the diff touches only the paths the item names; `uv run pytest`, `uv run ruff check .`, `uv run ruff format --check .` and `uv run ty check` all pass.

## Extra rules
