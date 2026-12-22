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

**Order of proof:** the model comes first, on recorded footage. A proven model
opens simulations, and simulations open real flights. Neither is planned or
dated until the model has proven itself.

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

One at a time. Each answers one question and ends with something to look at.
"Labels" are the boxes people draw by hand to teach the tool; they are slow to
make, so needing fewer is the point of the project.

| # | The question | What it shows at the end | When | Status |
|---|---|---|---|---|
| 01 | Can the data and the scoring be trusted? | [Write-up](docs/milestones/trusted-ground.md): yes, after fixes | 2026-09-29 to 10-01 | done |
| 02 | Which simple approach finds people best with few labels? | [Write-up](docs/milestones/off-the-shelf-bar.md): an ordinary detector beat a large pretrained model used as it comes | 2026-10-02 to 10-04 | done |
| 03 | Why does the tool fail at one site? [Show what we have](milestones/03-show-what-we-have.md) | Pictures of hits and misses, the reason, a first post | 2026-12-21 to 2027-01-08 | answered |
| 04 | Does letting the tool see more detail find more people? [See more detail](milestones/04-see-more-detail.md) | Before-and-after pictures, and a stronger score to beat | 2026-12-22 to 2027-01-22 | answered |
| 05 | Can the tool teach itself from footage nobody labelled? [Learn without labels](milestones/05-learn-without-labels.md) | A yes or no, with the gain in score. **The first test of the project's main idea** | 2026-12-22 to 2027-01-05 | **live** |
| 06 | Does a large pretrained model win once it is adapted to drone footage? | A side-by-side against milestone 04's score | about 3 weeks, up to EUR 30 | planned |
| 07 | Can unlabelled footage halve the labels needed? | A chart of score against number of labels, with and without it | about 4 weeks | planned |

- **Answered** means the work is finished and checked, and the owner's three
  closing lines are still to come.
- **Decision for the owner after each one:** go on, change course, or stop. A
  clear "no" is a result and gets written up.
- **Order:** 03 and 04 make the score fair, 05 is the cheapest test of the main
  idea, and 06 and 07 need rented or free graphics processors (GPUs).
- **Technical names:** 04 tiling, and enlarging thermal frames; 05
  self-training; 06 SigLIP 2 with LoRA; 07 self-supervised pretraining, judged
  as matching the 10% score with 5% of labels.
- **Parked:** using both cameras together, a whole flight end to end, video
  models, running on the drone. Each returns only as a question with a stop
  line. The review behind this plan is on #321.

## Versions (draft, not yet approved)

An outline. Only version 1 is planned in milestones; version 2 is planned when
version 1's results are in.

| Version | The question | Finished when |
|---|---|---|
| **1: prove it** (now) | Can a tool find people with few hand-drawn labels? | Milestones 01 to 07 are answered and written up, whatever the score |
| **2: make it good** | Can it find enough people to be useful? A large pretrained model adapted to drone footage, tiny people, several frames in a row, both cameras | It meets the finish line in [How good is good enough?](docs/good-enough.md) |
| **3: make it run** | Can it keep up with a live drone? A small model on the drone, against footage streamed to a computer on the ground | It works in simulation, then on a real flight |

Speed per frame and model size are recorded from milestone 05, so that version 2
does not build something version 3 cannot run.

## How the work runs

The way the owner and the agents work together is called Stepping Stones:
`docs/stepping-stones.md`.

- **Start of a session:** read this file, then the live milestone's file and
  its Log. That is the whole state; nothing lives only in a conversation.
- **End of a session:** add a dated line to the milestone's Log: what was
  done, what is next, what is blocked. Update `status/status.json`.
- **The board** is the org board "Portfolio" (project 15), as the domain
  rules set it out: issue types, org labels, one Milestone issue per
  milestone file with its work as sub-issues. Here: one experiment and one
  support task in progress at a time.
- **Status and decisions** live in `status/status.json`, drawn as a timeline by
  `status/index.html`. Decisions waiting on the owner are listed there, each
  with what it unlocks, a default and a date.
- **Tooling and process work** goes on the one "Meta" issue. While a milestone
  is live it never takes the experiment's place, and no tooling pilot runs
  here.
- **Roles:** the owner sets direction, approves milestones and spend, and
  writes the Log expectation lines and the Owner section. Claude agents do the
  engineering.
