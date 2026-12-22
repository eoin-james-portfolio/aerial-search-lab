# Working rules

Carries what the 148-line CLAUDE.md held that is not needed every session.

## Board and issues
- One org board, "Portfolio" (project 15), holds every open issue; the rules are in the domain's `portfolio.md`, "Board and labels".
- One `Milestone` issue per file in `milestones/`, with its tasks as sub-issues. The live milestone's Log is the status.
- Milestone files open with "In plain words": a project manager who writes no code can read that part alone.
- Labels, standing issues and board commands: `docs/knowledge/recipes.md`, "Work the board".

## Merge and review
- `main` is protected: `checks` and `gate` (title, issue link, size under 400 lines, protected paths) must pass; merge through GitHub, `gh pr merge <n> --auto --squash`, never locally.
- Commits are signed locally (setup in `recipes.md`); main does not require verified signatures because agent commits cannot verify yet (#215).
- Every PR closes an issue, except Dependabot PRs.
- Logic under `shared/` or `projects/*/src/`, experiments and metrics get `/code-review` before auto-merge; docs and config are read by a human. The PR Evidence section holds pasted output of a re-run of the checks.
- Settings walls (`.claude/settings.json`): no force-push or push to `main`; no deletion under `data/raw/` or in S3; no `npm install`; Archify `brands` and `preview` denied; `aws *`, `gh repo edit|delete`, `gh release` ask first.

## Experiments (detail)
- `start_run` (`shared/aerial_search/src/aerial_search/run.py`) enforces clean-tree runs, fails closed, never fetches (run `git fetch` first) and never overwrites a run directory.
- Run directory is the only place a run writes, except the feature cache and `--checkpoint-dir`. `run.json` records commit, config, seed, machine, input SHA-256s; `started` means crashed or running, `failed` records the error.
- Report negative results: what was expected, what happened, the likely reason.

## Documentation homes
Why and the milestone plan: `project.md`. How the project is run: `docs/stepping-stones.md`. Status: the live milestone's Log in `milestones/`. Tasks: the board. Decisions: `docs/decisions.md`. Evidence: `docs/<topic>-review.md`. Guide notes: `docs/guide/notes/<issue>.md`, deleted once in a chapter. Changelog: `recipes.md`, "Write a changelog entry".
