# Agent factory onboarding

Facts an outside agent system (the "agent factory") needs to work in this
repo. aerial-search-lab is the factory's first pilot. Written 2026-12-18 from
the repo itself; the repo's `CLAUDE.md` and `project.md` win where they differ.

Names in full: GitHub account `eoin-james-portfolio` (an organisation), AWS
account `Portfolio` (region eu-west-1).

## 1. What work happens here

| Kind | Share of commits since 2026-09 | Examples |
|---|---|---|
| Docs and write-ups | ~35% | milestone write-ups, results docs, guide, decisions |
| Features | ~23% | shared evaluation, cloud launcher, tiled inference |
| Chores, CI, dependencies | ~18% | config, Dependabot bumps |
| Refactors | ~13% | the shared runner, module moves |
| Fixes and tests | ~11% | |

ML training runs are the point of the repo, but few have run lately because
GPU compute is blocked (see 4). No simulator work yet; a simulator run is a
planned stretch goal (#296).

## 2. How each kind is proven done

| Kind | Proof |
|---|---|
| Code | `uv run pytest`, `uv run ruff check .`, `uv run ruff format --check .`, `uv run ty check`; CI job `checks` plus the required `gate` job |
| Any PR | Closes an issue (`Closes #N`) |
| Changes under `shared/` or `projects/*/src/`, experiments, metrics | `/code-review` run, and the PR says so |
| A result | From a clean commit on `main`, with `run.json` `"status": "completed"`. Branch or dirty-tree runs use `--scratch` and are never quoted |
| A reported score | Split by site-day, per fold plus mean and spread, `ap_iou50` beside every `ap_iou25`, traced to a committed config |
| A figure | SVG under `docs/figures/` |

## 3. Never touch

| Path | Why |
|---|---|
| `data/` | Git-ignored; the raw dataset is 41 GB. Never delete under `data/raw/`. Worktrees get a symlink to the main checkout's copy |
| The project's S3 bucket | Durable data copy. Never delete |
| `outputs/` | Run artefacts, written by code only |
| `.venv/` | Built by `uv sync` |
| `shared/aerial_search/src/aerial_search/data/checksums/` | Pins the dataset. Change only on purpose |
| `projects/*/tests/fixtures/golden/` | Pinned run outputs. Rewrite only with `UPDATE_GOLDEN=1` for an intended change |

## 4. What runs need

- Set up: `uv sync --dev` (network: PyPI; model downloads from Hugging Face).
- Laptop: Apple M4, 24 GB. Runs are sized under 30 minutes; anything over one
  hour goes off the laptop.
- GPU: the AWS account `Portfolio` has a SageMaker launcher built, but its GPU
  quota is 0, so no job has run (#115). The owner chose Kaggle as the lead for
  GPU runs, Modal as fallback (2026-12-18, #299).
- Paid compute always needs the owner's approval and a month-to-date spend
  check first.
- AWS calls need the owner's SSO sign-in.

## 5. Rules an outside tool may clash with

- Every change goes through a PR; no direct commits to `main`. Squash merge
  once checks are green and review is clean.
- Commits: conventional (`feat:`, `fix:`, `docs:`, `chore:`, `refactor:`,
  `test:`) with the issue number. Branches: `<type>/<issue>-<slug>`.
- Public repo: no local paths, secrets or employer names.
- Opus or Fable models only where a wrong answer corrupts results (pairing,
  splits, metrics and their reviews).
- Publishing (posts, releases, repo settings) is the owner's call.
- Plans and tasks live on the repo's GitHub project board and issues.
- Tests protect what would silently corrupt results; no tests written for
  coverage.

## 6. Neighbours and layout

Independent of the other repos in the GitHub account `eoin-james-portfolio`.
It inherits CI workflows, the ruff config and labelling rules from that
account's `.github` repo.

A uv-workspace monorepo: `shared/aerial_search/` (shared evaluation, the
`aerial-search` CLI), `projects/<approach>/` (one package per approach),
`tools/`, `docs/`. Start with `docs/knowledge/map.md`.

## 7. First items for the pilot

Docs only, in this order:

| Issue | Done when |
|---|---|
| #299 | One `docs/decisions.md` line: Kaggle lead, Modal fallback, linking #115 |
| #298 | README "Where it's at" dated and true on `main` today, no new numbers |
| #283 | M1 expected result, detector and input resolution in `docs/decisions.md`, before any M1 run |

#283 and #299 both edit `docs/decisions.md`: run them one after the other.

The owner's product plan (showcases, on/off rule, lead agent) is #296. The
factory does not replace it; the owner decides whether the factory runs it.
