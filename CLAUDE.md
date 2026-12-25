# aerial-search-lab

A lab of approaches that detect people in drone RGB and thermal footage with few labels, all scored by one shared evaluation. `project.md` (the charter and milestone table) overrides anything here that conflicts with it.

@project.md

## Start and end of a session
- Start: `project.md`, then the live milestone's file in `milestones/` and its Log. That is the whole state.
- End: add a dated line to that Log (done, next, blocked) and update `status/status.json`. Tooling ideas go on "Meta" (#329). Every new issue goes on the org board: `gh project item-add 15 --owner eoin-james-portfolio --url <issue-url>`.

## Project page
Goals, milestones and what done means are in `project.md`; the page's facts are in `status/project-page.json`. Use the `portfolio-project-management:run-project` skill to pick up the work, and when a step finishes, a result lands, a run fails, a date moves, the owner is needed, or a milestone ends.

## Status page
- How the project is run with its owner, what an explainer page holds, and the review after each milestone: `docs/stepping-stones.md`.
- `status/status.json` holds the state in plain words: now, next, timeline, decisions waiting on the owner, what changed. `status/index.html` draws it at https://claude.ai/artifact/WdKj7HrQn1ktsyEKbXvNUM (private to the owner).
- Update it in the same PR when a step finishes, a result lands, a date moves, something blocks, or a decision opens or closes. After the merge, publish both files to artifact `efeb5650-e8cd-493f-9304-59dc066f748e` and read any comments left on the page.
- A decision states why it matters, what it unlocks, the options, a suggestion, the default and a date. Something that more access, money or hardware would speed up is a decision too.
- Asked "how are things going?": refresh the file, then answer in this order: what changed since the last update, where the live milestone stands against its end date, what is needed from the owner, what comes next. Link the page.

## Run
- Set up: `uv sync --dev` (a fresh worktree has no environment)
- Test: `uv run pytest`
- Lint and types: `uv run ruff check --fix . && uv run ruff format . && uv run ty check`

## Layout
- `shared/aerial_search/`: shared package (evaluation, `run.py`, data checks); `projects/*/src/`: one package per approach
- `tools/`: one-off scripts; `tools/install_archify.sh` installs the git-ignored Archify diagram skill
- `docs/knowledge/`: `map.md` (start here), `recipes.md` (how to run things), `decisions.md`, `gotchas.md`
- `milestones/`: one file per milestone from 03 on (01 and 02 are in `docs/milestones/`)
- `docs/working-rules.md`: board, review and changelog details; `docs/guide/`: build-up guide

## Rules
- `data/` is git-ignored: raw WiSARD (41 GB) lives in `data/raw/wisard-full/` of the main checkout (first path of `git worktree list`); worktrees get a symlink. Durable copy: S3 bucket `ssl-aerial-person-detection-data-eu-west1`. Never delete under `data/raw/` or in S3.
- Data you cannot reach: stop and say so. Never invent figures. Pinned by `shared/aerial_search/src/aerial_search/data/checksums/wisard-full.tsv.gz`; normal runs verify against it, `--scratch` skips it.
- A quoted result comes from a clean commit on `main` with `run.json` `"status": "completed"`. Branch or dirty-tree runs use `--scratch` and are never quoted. Every number in a doc traces to a committed config, or is removed.
- Splits are by site-day, never by clip or frame. Report per fold plus mean and spread. Show `ap_iou50` beside every `ap_iou25`.
- GPU: Modal (`tools/modal_job.py`), inside its $30 monthly credit, which other projects share: check `modal billing report --for "this month"` before a batch. Kaggle's free hours are left to Kaggle projects (#417). The SageMaker quota is 0, so the launcher below is parked.
- Cloud: `aerial-search sagemaker-train` (`ml.g4dn.xlarge`, spot only) EUR 15 per run and EUR 60 per month; `sagemaker-train-head` (`ml.m5.xlarge` spot, 2 h) EUR 5 per month. Ask before any run, and check month-to-date spend first. AWS resource names keep the old repo name on purpose (#160).
- Laptop runs: size under 30 minutes; over one hour goes to the cloud within those limits.
- Test what would silently corrupt results (pairing, splits, labels, metrics); skip tests that restate the code.
- Opus only where a wrong answer corrupts results: pairing, splits, metrics and their reviews.
- Publishing a blog post, release or repo setting is the owner's call.

## Done means
- `pytest`, `ruff check`, `ruff format --check` and `ty check` pass (CI job `checks`, plus the `gate` job).
- PR closes an issue; changes under `shared/` or `projects/*/src/`, experiments and metrics are `/code-review`ed, and the PR says so.
