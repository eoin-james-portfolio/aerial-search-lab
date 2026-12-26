# Aerial person detection for search and rescue

[![ci](https://github.com/eoin-james-portfolio/aerial-search-lab/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/eoin-james-portfolio/aerial-search-lab/actions/workflows/ci.yml)

A personal research lab, run like a thesis: one question, several
approaches, one honest evaluation. The question is how to find people in
drone footage from RGB (ordinary) and thermal (infrared) cameras when footage
is plentiful and labels, the boxes drawn by hand, are scarce. Each approach
lives in its own folder under [projects/](projects/), and all of them are
scored by the same shared evaluation in [shared/](shared/aerial_search/): the
same data, the same held-out site-days, the same metrics and the same record
of how every run was made. Failures are written up with the same care as
successes.

## Why

Search and rescue teams record far more footage than anyone can label, so a
detector that needs a large labelled dataset is of little use to them. The two
cameras also fail differently: thermal picks up warm rocks and animals, RGB
loses people in darkness and under foliage. The plan is to start from a
pretrained vision model, adapt it with self-supervised learning (learning from
unlabelled footage), train a person detector on a small share of the labels,
and measure everything on flights the model has never seen.
[project.md](project.md) has the purpose, the direction and the list of initiatives.

![Pipeline diagram. RGB and thermal drone footage, mostly unlabelled, is paired frame by frame. A pretrained vision foundation model is adapted to the paired footage with self-supervised learning. A person detector is trained on top using a small labelled fraction, then evaluated on flights the model has never seen.](docs/figures/pipeline.svg)

## Approaches

Scores of the [earlier plan](docs/archive/plan-2026-12/plan.md): mean ± sample sd over the four held-out site-days at 10% of the training
labels, as `ap_iou25` / `ap_iou50` (explained under Earlier plan); the
per-fold scores are in each project's README.

| Project | Approach | Status | RGB | Thermal | Source |
|---|---|---|---|---|---|
| [finetuned-detector](projects/finetuned-detector/) | A COCO-pretrained Faster R-CNN fine-tuned on the few labels: the bar | In use: the current initiative builds on it | 0.163 ± 0.042 / 0.046 ± 0.011 | 0.256 ± 0.220 / 0.137 ± 0.146 | [results](docs/supervised-baseline-results.md) |
| [frozen-head](projects/frozen-head/) | A small head on frozen SigLIP 2 features | Results in; below the bar | 0.113 ± 0.075 / 0.006 ± 0.005 | 0.129 ± 0.096 / 0.007 ± 0.005 | [results](docs/supervised-baseline-results.md) |

## Where it's at (2026-12-26)

The current initiative is [finding people in drone footage with few
labels](initiatives/few-labels/initiative.md): 60 labelled pictures for each test, at places
the model has never seen.

| Milestone | State |
|---|---|
| [1. Sort the footage and check the labels](milestones/few-labels/01-sort-the-footage.md) | Closed, partly met: one of four public datasets could not be downloaded at the time |
| [2. Build a tool that marks people in a clip](milestones/few-labels/02-first-tool.md) | Live: main runs done, the last training runs wait for free GPU credit |
| [3. Swap in DINOv2, a large pretrained model](milestones/few-labels/03-swap-in-dinov2.md) | Test and code ready, nothing scored |
| [4. Teach it from footage nobody labelled](milestones/few-labels/04-learn-from-unlabelled-footage.md) | Test written, training code in progress |
| [5. Cut the false alarms](milestones/few-labels/05-cut-the-false-alarms.md) | Test written, first fix rehearsed on tuning pictures |
| [6. The final test at hidden places](milestones/few-labels/06-test-on-hidden-places.md) | Test written |

The dated log is [docs/progress.md](docs/progress.md).

## Results so far

### Current initiative: few labels against every label

People found per 100 at 1 false alarm per picture, by the small detector that later models have
to beat. Mean of four check-up places, with the lowest and highest of three repeats.

| Camera | 60 labelled pictures | Every label | Gap |
|---|---|---|---|
| Colour | 53.6 (51.3 to 55.0) | 58.6 (57.0 to 59.8) | +4.96 |
| Heat | 66.6 (65.5 to 67.7) | 63.6 (62.6 to 65.1) | -3.03 |
| Heat, every label trained ten times longer | the same | 68.6 (67.9 to 68.9) | +1.96 |

- **No verdict yet.** The claim was a gap of at least 5. Neither camera shows one, and colour's
  gap cannot be told from 5. Colour's longer runs are still to come.
- **Heat does not show that more labels hurt.** The gap turned positive with longer training.
- **The hardest places** for the few-label detector are Carnation in colour (40.8) and FHL in
  heat (55.7).

Source: [milestone 2's Log](milestones/few-labels/02-first-tool.md#log).

### Earlier plan

These scores use other splits, label sets and measures, so they cannot be compared with the
table above. They are mean AP over four
held-out site-days, shown as `ap_iou25` / `ap_iou50` (a box counts as right at
a quarter or half overlap with the true box), one seed per run unless the row
says otherwise. Per-fold
tables and spread are in the linked results.

| Claim | Number | Source |
|---|---|---|
| A fine-tuned detector beats a frozen foundation-model head with few labels (RGB, 10% of labels) | 0.163 / 0.046 against 0.113 / 0.006 | [Milestone 2](docs/milestones/off-the-shelf-bar.md), [results](docs/supervised-baseline-results.md) |
| Same, thermal, 10% of labels | 0.256 / 0.137 against 0.129 / 0.007 | [Milestone 2](docs/milestones/off-the-shelf-bar.md), [results](docs/supervised-baseline-results.md) |
| With all labels neither is clearly ahead on `ap_iou25`, but the detector's boxes are tighter (RGB; thermal) | 0.204 / 0.060 against 0.250 / 0.056; 0.294 / 0.176 against 0.302 / 0.083 | [Milestone 2](docs/milestones/off-the-shelf-bar.md) |
| Resolution is the largest lever found (RGB, MtErie fold, 100%, one run) | 0.779 / 0.448 at full frame against 0.213 / 0.065 shrunk | [results](docs/supervised-baseline-results.md) |
| Faint people are missed more often than bright ones (thermal, FHL fold, 100%, people of 16 px or more, 3 seeds) | recall 0.239 against 0.627, a ratio of 0.38 (95% interval 0.23 to 0.60) | [Milestone 03](milestones/03-show-what-we-have.md#result) |
| Thermal needs no special input handling: equalising contrast hurts | -0.050 (10%) and -0.137 (100%) in mean `ap_iou25` | [ablation](docs/thermal-input-ablation.md) |
| The pairing is verified | 14,834 RGB and thermal pairs from 17 clip pairs | [Milestone 1](docs/milestones/trusted-ground.md), [review](docs/wisard-pairing-review.md) |

![Mean test AP over four held-out site-days, frozen SigLIP 2 plus a head against a fine-tuned detector, RGB and thermal](docs/figures/off-the-shelf-bar.svg)

## How to read this repo

Start with `project.md`, then the initiative it lists and its live milestone.

**Code**
- `shared/aerial_search/`: the shared evaluation (data, folds, frame
  selection, metrics, tables, run provenance, cloud runs) and the
  `aerial-search` command.
- `projects/<name>/`: one approach each, with its own README.
- `tools/`: one-off scripts worth keeping.

**Story**
- `docs/progress.md`: what is now true, newest first.
- `milestones/few-labels/`: the current milestones: test, log and result of each.
- `docs/milestones/` and `milestones/0N-*.md`: write-ups of the earlier plan's milestones.
- `docs/guide/`: a step-by-step account of how it was built, mistakes included.
- `docs/blog/`: short result-led posts.
- `CHANGELOG.md`: key changes in two minutes.
- `docs/decisions.md`: every technical choice, one line each.

**Results**
- `docs/detection-head-results.md`: the frozen-feature head, per fold.
- `docs/supervised-baseline-results.md`: the fine-tuned detector, per fold.
- `docs/thermal-input-ablation.md`: three ways to feed thermal frames in.
- `docs/figures/`: the pipeline diagram and the Milestone 2 chart.

**Design**
- `docs/detection-head-design.md`: how the head is built.
- `docs/forward-pass-cost.md`: what one model pass costs on the laptop.

**Reviews** (the evidence behind a decision)
- `docs/wisard-pairing-review.md`: how RGB and thermal frames are paired.
- `docs/site-folds-review.md`: how the data is split.
- `docs/evaluation-metric-review.md`: why the metric is `ap_iou25`.
- `docs/label-completeness-review.md`: how many people have no box.
- `docs/model-and-dataset-review.md`: why SigLIP 2.
- `docs/third-party-skills-review.md`: outside agent skills considered.

**Rules:** [project.md](project.md) is why and what next; [CLAUDE.md](CLAUDE.md) is how.

## Setup

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync --dev      # the workspace: shared/ and every project
uv run pytest
uv run ruff check .
uv run aerial-search --help
```

## Starting a new approach

Copy `projects/_template`, write the expected results before the first run,
and register its commands. The steps are in [projects/README.md](projects/README.md).

## How this project is run

Claude agents do the engineering and the owner directs. Work is planned as
[milestones](milestones/) and [issues](https://github.com/eoin-james-portfolio/aerial-search-lab/issues),
each written so that an agent with no prior context can pick it up.

## Licence

MIT. See [LICENSE](LICENSE).
