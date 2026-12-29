# Project

The charter of this repo: why it exists, where it is going, and the list of
initiatives. It replaces `INTENT.md` (#321) and changes rarely. How every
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

The direction, not the plan; each initiative holds its own plan.

1. **Foundation:** a pretrained vision model adapted to aerial RGB and thermal.
2. **Self-supervised learning** on unlabelled footage.
3. **Person detection** trained with few labels on top of those.
4. **Later:** semi-supervised labelling, video and temporal models, edge
   deployment.

**Order of proof:** the model comes first, on recorded footage. A proven model
opens simulations, and simulations open real flights. Neither is planned until
the model has proven itself.

Techniques should be at or near the state of the art by a later milestone if
not at the first. Older methods are welcome as baselines. The order can change
as results come in.

## Initiatives

An initiative is one big push with its own goals, milestones and limits.

| Initiative | What it is | State |
|---|---|---|
| [Find people in drone footage with few labels](initiatives/few-labels/initiative.md) | A model and a tool that mark people in a drone clip, using a large pretrained model, unlabelled footage and under 200 labelled pictures | Approved 2026-12-25, milestone 3 live |

**History:** milestones 01 to 07 of the earlier plan are in
[the archive](docs/archive/plan-2026-12/plan.md). Their records are
[01](docs/milestones/trusted-ground.md), [02](docs/milestones/off-the-shelf-bar.md),
[03](milestones/03-show-what-we-have.md), [04](milestones/04-see-more-detail.md),
[05](milestones/05-learn-without-labels.md) and [06](milestones/06-cut-false-alarms.md).

## Limits

- **Non-goals:** a production SAR product or a certified safety system; leaderboard
  chasing without a link to label scarcity; completing a fixed roadmap.
- **GPU:** Modal, inside its $30 monthly credit, which other projects share. Kaggle's free
  hours are for Kaggle projects and the few-labels initiative. The AWS SageMaker GPU quota is 0.
- **Always the owner's call:** spending, deleting and publishing.

## How the work runs

- **Start of a session:** read this file, the initiative, then its live milestone's file and
  Log. That is the whole state; nothing lives only in a conversation.
- **End of a session:** add a dated line to the milestone's Log (done, next, blocked) and
  update the initiative's doc.
- **After a plan is approved, nothing waits for the owner** except spending beyond the
  budget, deleting and publishing.
- **The board** is the org board "Portfolio" (project 15), used as the domain rules set out.
- **Tooling and process work** goes on the one "Meta" issue. While a milestone is live it
  never takes the experiment's place.
- **Roles:** the owner sets direction and approves plans and spend. Claude agents do the
  engineering.
