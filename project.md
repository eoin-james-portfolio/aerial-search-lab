# Project

The charter of this repo: why it exists, where it is going, and the list of
milestones. It replaces `INTENT.md` (#321) and changes rarely. How every
portfolio repo runs (value, milestones, seeds, asks, the owner's checkpoints)
is in the domain rules, `portfolio.md`; this file only adds to them.

**Kind:** lab (open-ended; one milestone at a time, at most 8 weeks each).

## Purpose

Detect people in drone footage from RGB and thermal (infrared) cameras, for
search and rescue (SAR).

## The problem

Drone footage is plentiful; labels are not. A SAR team can record hours of
flights, but nobody has time to draw boxes on them. An approach that needs a
large labelled dataset does not transfer to the real world.

**Operating premise:** labels are scarce, even when a dataset has them. Where
a public dataset is fully labelled, we hide most of the labels and measure how
far unlabelled footage takes us. The scarcity is the thesis.

## Direction

The direction, not the plan; the milestone table below is the plan.

1. **Foundation:** a pretrained vision model adapted to aerial RGB and thermal.
2. **Self-supervised learning** on unlabelled footage, including the
   RGB-thermal pairing as a free training signal.
3. **Person detection** trained with few labels on top of those.
4. **Later:** semi-supervised labelling, video and temporal models, edge
   deployment.

Techniques should be at or near the state of the art by a later milestone if
not at the first. Older methods are welcome as baselines. The order can change
as results come in.

## Non-goals

- A production SAR product or a certified safety system.
- Leaderboard chasing without a link to label scarcity.
- Completing a fixed roadmap.

## Compute

- Laptop (Apple M4, 24 GB): runs under 30 minutes.
- GPU: Kaggle first, Modal as the fallback (decided 2026-12-18). The AWS
  SageMaker GPU quota is 0, so the SageMaker launcher is parked.
- Paid compute needs the owner's approval: what the laptop showed, what the
  run adds, and its cost. Limits are in `CLAUDE.md`.

## Milestones

Numbering continues from the two finished in October. Only the live or next
milestone has a file; the rest are a line here until they come up.

| # | Milestone | Dates | Status | Link |
|---|---|---|---|---|
| 01 | Trusted ground: pairing, site-day folds, scoring | 2026-09-29 to 10-01 | done | [write-up](docs/milestones/trusted-ground.md) |
| 02 | Off-the-shelf bar: fine-tuned detector beats frozen SigLIP 2 at 1–10% of labels | 2026-10-02 to 10-04 | done | [write-up](docs/milestones/off-the-shelf-bar.md) |
| 03 | Show what we have: explain thermal Carnation, draw boxes, Showcase 0 | 2026-12-21 to 2027-01-08 | live | [file](milestones/03-show-what-we-have.md) |
| 04 | A bar worth beating: does full resolution lift the baseline? | 2 weeks | planned | |
| 05 | Does unlabelled footage help at all? Self-training at 1% and 10% | 2 weeks, laptop | planned | |
| 06 | Does a foundation model help once it can adapt? SigLIP 2 with LoRA | 3 weeks, GPU, EUR 30 | planned | |
| 07 | Learning from footage nobody labelled: self-supervised pretraining | 4 weeks, GPU | planned | |

Parked, each returns only as a milestone with a claim and a kill line: fusing
the two cameras, a whole flight end to end for a rescue team, temporal models,
onboard (edge) deployment.

Why this order: 03 and 04 fix the yardstick, so later milestones beat a
detector that can see the people. 05 is the cheapest test of the thesis and
needs no GPU, so the thesis is tested by about week 5, not last. 06 and 07
follow the direction above and need the GPU. The reasoning and the full review
behind it are on #321.

## How the work runs

- **Start of a session:** read this file, then the live milestone's file and
  its Log. That is the whole state; nothing lives only in a conversation.
- **End of a session:** add a dated line to the milestone's Log: what was
  done, what is next, what is blocked.
- **The board** is the org board "Portfolio" (project 15), as the domain
  rules set it out: issue types, org labels, one Milestone issue per
  milestone file with its work as sub-issues. Here: one experiment and one
  support task in progress at a time.
- **Asks to the owner** go on the "Needs you" issue (#328), each with a
  default and a date.
- **Tooling and process work** goes on the one "Meta" issue. While a milestone
  is live it never takes the experiment's place, and no tooling pilot runs
  here.
- **Roles:** the owner sets direction, approves milestones and spend, and
  writes the Log expectation lines and the Owner section. Claude agents do the
  engineering.
