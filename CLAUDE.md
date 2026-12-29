# aerial-search-lab

A lab of approaches that detect people in drone RGB and thermal footage with few labels, all scored by one shared evaluation. `project.md` (the charter and list of initiatives) overrides anything here that conflicts with it.

@project.md

## Start and end of a session
- Start: `project.md`, the initiative, then its live milestone's file and Log. That is the whole state.
- End: add a dated line to that Log (done, next, blocked) and update the initiative's doc. Tooling ideas go on "Meta" (#329). Every new issue goes on the org board: `gh project item-add 15 --owner eoin-james-portfolio --url <issue-url>`.

## Initiatives
Big pieces of work are agreed in `initiatives/<name>/initiative.md` and shown in one doc, drawn from `doc.json` beside it. Use the `initiatives` skills: `shape-idea` for a new idea; `plan-initiative` to plan it; `update-doc` when a step finishes, a result lands, a run fails, the plan changes or the owner is needed; `close-milestone` and `close-initiative` when one ends. After the plan is approved, nothing waits for the owner.

## Run
- Set up: `uv sync --dev` (a fresh worktree has no environment)
- Test: `uv run pytest`
- Lint and types: `uv run ruff check --fix . && uv run ruff format . && uv run ty check`

## Layout
- `shared/aerial_search/`: shared package (evaluation, `run.py`, data checks); `projects/*/src/`: one package per approach
- `tools/`: one-off scripts; `tools/install_archify.sh` installs the git-ignored Archify diagram skill
- `docs/knowledge/`: `map.md` (start here), `recipes.md` (how to run things), `decisions.md`, `gotchas.md`
- `initiatives/`: one folder per initiative; `milestones/<initiative>/`: its milestone files. Files straight in `milestones/` belong to the archived plan
- `docs/working-rules.md`: board, review and changelog details; `docs/guide/`: build-up guide

## Rules
- `data/` is git-ignored: raw WiSARD (41 GB) lives in `data/raw/wisard-full/` of the main checkout (first path of `git worktree list`); worktrees get a symlink. Durable copy: S3 bucket `ssl-aerial-person-detection-data-eu-west1`. Never delete under `data/raw/` or in S3.
- Data you cannot reach: stop and say so. Never invent figures. Pinned by `shared/aerial_search/src/aerial_search/data/checksums/wisard-full.tsv.gz`; normal runs verify against it, `--scratch` skips it.
- A quoted result comes from a clean commit on `main` with `run.json` `"status": "completed"`. Branch or dirty-tree runs use `--scratch` and are never quoted. Every number in a doc traces to a committed config, or is removed.
- Splits are by site-day, never by clip or frame. Report per fold plus mean and spread. Show `ap_iou50` beside every `ap_iou25`.
- GPU: Modal (`tools/modal_job.py`), inside its $30 monthly credit, which other projects share: check `modal billing report --for "this month"` before a batch. Kaggle's free hours are also open to the few-labels initiative (`tools/kaggle_push.py`, at most two jobs at once); other work leaves them to Kaggle projects (#417). The SageMaker quota is 0, so the launcher below is parked.
- Cloud: `aerial-search sagemaker-train` (`ml.g4dn.xlarge`, spot only) EUR 15 per run and EUR 60 per month; `sagemaker-train-head` (`ml.m5.xlarge` spot, 2 h) EUR 5 per month. Ask before any run, and check month-to-date spend first. AWS resource names keep the old repo name on purpose (#160).
- Laptop runs: size under 30 minutes; over one hour goes to the cloud within those limits.
- Test what would silently corrupt results (pairing, splits, labels, metrics); skip tests that restate the code.
- Opus only where a wrong answer corrupts results: pairing, splits, metrics and their reviews.
- Publishing a blog post, release or repo setting is the owner's call.

## Done means
- `pytest`, `ruff check`, `ruff format --check` and `ty check` pass (CI job `checks`, plus the `gate` job).
- PR closes an issue; changes under `shared/` or `projects/*/src/`, experiments and metrics are `/code-review`ed, and the PR says so.
