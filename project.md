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

## Goals

For version 1. Agreed 2026-12-24. The targets are guesses. "Found" counts labelled
people at a site the tool never trained on, with a tenth of the labels, as the
mean of the four test sites unless the goal says otherwise. Each goal is judged on
its weaker camera. Current values are in `status/project-page.json`.

| Goal | Target | Why this target | Measured how | Status |
|---|---|---|---|---|
| Finding people | 80% | A guess; no published requirement was found (`docs/good-enough.md`) | People found at one false alarm per picture, each camera, three repeats | agreed 2026-12-24 |
| Finding people at the hardest site | 60% | A guess; an average hides a site where the tool fails | The same test, lowest of the four sites | agreed 2026-12-24 |
| Finding people with few false alarms | 50% | A guess; about today's level, with a tenth of the false alarms | The same test at one false alarm per ten pictures | agreed 2026-12-24 |
| Learning from unlabelled footage | half the labels, same score | Labels are the scarce part, so this is the project's main idea | 5% of the labels plus unlabelled footage against 10% of the labels, three repeats | agreed 2026-12-24 |

## Done

For version 1. Agreed 2026-12-24.

**Finished when**

- Milestones 01 to 07 are done or stopped, and each has a write-up, whatever the
  score. Evidence: the milestone files.
- Every goal has a final value for each camera beside its target, from completed
  runs on `main`. Evidence: `status/project-page.json`.
- The question "can unlabelled footage halve the labels needed?" has a yes or a
  no. Evidence: milestone 07's comparison.

**Ends early if**

- Milestones 05 and 07 both stop early, for both cameras and for any of their stop
  conditions. No use for unlabelled footage was shown, and that is written up.
- It is 2027-04-30. What exists by then is written up.

## Expectations

- **Hard parts:** people a few pixels wide; heat pictures where the ground is as
  warm as a person; self-made labels that repeat the tool's own mistakes.
- **What may not work:** learning from unlabelled footage at all. No published
  result was found for thermal drone footage. The targets of 80%, 60% and 50% are
  guesses and may be out of reach in version 1; missing them does not keep it open.
- **What four test sites cannot show:** how the tool does at other places, seasons
  or cameras.
- **Out of scope:** a production SAR product or a certified safety system;
  leaderboard chasing without a link to label scarcity; completing a fixed
  roadmap; simulations, real flights and running on a drone (later versions).

## Milestones

One at a time. Each answers one question and ends with something to look at.
"Labels" are the boxes people draw by hand to teach the tool; they are slow to
make, so needing fewer is the point of the project. A "fold" is a test on one site
and day the tool never trained on; there are four. "Score" is `ap_iou25`, from 0
to 1.

| # | Name | The question | Goal it should move | Done when | Stops if | When | Status |
|---|---|---|---|---|---|---|---|
| 01 | Build a fair test | Can the data and the scoring be trusted? | Finding people | One set of picture pairs, made by committed code and checked by eye. No flight in two splits. Scoring tested against hand-computed answers. A starting model chosen, and a write-up. | Missing: no stop condition was set | 2026-09-29 to 10-01 | done |
| 02 | Set a score to beat | How well does a simple approach find people with few labels? | Finding people | A frozen large model and a fine-tuned detector scored on all four folds, both cameras, with 1, 5, 10 and 100% of the labels. The heat-camera input test done, and a write-up. | Missing: no stop condition was set | 2026-10-02 to 10-04 | done |
| 03 | Map where it fails | Where does it miss people, and why? | Finding people at the hardest site | The reason is known and backed by pictures and numbers. Ruling out the first guess also counts. | Three working days on the question give no clear answer | 2026-12-21 to 12-22 | parked |
| 04 | Find smaller people | Does showing it more detail find more people? | Finding people | A clear yes or no on all four sites, repeated three times. Yes is a score gain of at least 0.10 in colour, or 0.05 in heat, in at least 3 of 4 folds. | The small trial gains under 0.04 in colour, or under 0.03 in heat | 2026-12-22 | parked |
| 05 | Learn from its own labels | Can the tool teach itself from footage nobody labelled? | Learning from unlabelled footage | A yes or no per camera. Yes: with 1% of the labels, a score gain of at least 0.05 over equal training on labels alone, in at least 3 of 4 folds, over three repeats. | Per camera: having all labels gains under 0.05 over few, the trial gains under 0.02, or it finds fewer people under 32 pixels after one change | 2026-12-22 to 2027-01-05 | live |
| 06 | Cut false alarms | Does a larger model, adapted to drone footage, find more people at the same few false alarms? | Finding people with few false alarms | Compared with the best detector so far (04's pieces, 05's longer training) at 1% and 10% of the labels, four folds, three repeats, at one false alarm per picture and one per ten. A win is a score lead of at least one standard deviation over folds, in at least 3 of 4. | Three weeks or EUR 30 are spent without a win | 2027-01-06 to 01-26 | approved |
| 07 | Need half the labels | Can unlabelled footage halve the labels needed? | Learning from unlabelled footage | 5% of the labels plus unlabelled footage is compared with 10% and with 5% of the labels alone, four folds, three repeats. Matching 10% and beating 5% alone is a yes. | 5% of the labels alone already matches 10%, or a small trial at 1% of the labels, where there is most to gain, shows none | 2027-01-27 to 02-23 | approved |

- **Approved:** all seven, 06 and 07 on 2026-12-24. **Next action:** finish 05's small trial, colour
  at FHL and heat at MtErie (#396). The first of three repeats is scored; the
  other two wait for free GPU hours on 2026-12-26.
- **Names and dates:** renamed on 2026-12-23 so that each name says what the
  milestone delivers; numbers and records are unchanged. 06 and 07 were
  moved up to follow 05 without a gap.
- **07, change from the plan review:** the comparison with 5% of the labels alone is added.
  Milestone 05 found that 10% of the labels scores close to all of them, so 5%
  could match 10% without any unlabelled footage, and the test would prove nothing.
- **Where the conditions come from:** 01 and 02 from their epics (#13, #14); 03 to
  05 from the milestone files, which hold them in full; 06 and 07 from the plan
  review on #321, with the changes below.
- **01, one exception:** a site filmed in a single flight has validation frames
  from the same flight as its training frames, at least 250 frames apart
  (`docs/site-folds-review.md`). The test site is never shared.
- **04:** the heat numbers were set after milestone 03 and before any heat run.
- **05 was amended** on 2026-12-23, before any run at 1%: the plan at 10% of the
  labels had stopped for lack of room, and the owner chose 1%. The lines did not
  change. "One change" means the score cutoff or the ignored regions.
- **06, change from the plan review:** the plan review covered the colour camera and one false
  alarm level. Both cameras and the stricter level are added because no milestone
  aimed at few false alarms, and the heat camera is the weaker one. That an adapted
  large model gives fewer false alarms is a guess to test.
- **06, bar raised:** it is compared with the longer-trained detector from 05, not
  04's, because the longer training scored higher. It does not depend on 05's
  answer; 07 follows it so that the better of the two models is used.
- **After each one:** the owner decides to go on, change course or stop. A clear
  "no" is a result and gets written up. 03 and 04 are `parked`: their
  work is finished and checked, and the owner's three closing lines, which the
  portfolio rules ask for, are still to come.
- **Order:** 03 and 04 make the score fair, 05 is the cheapest test of the main
  idea, and 06 and 07 need rented or free graphics processors (GPUs).
- **Technical names:** 04 tiling, and enlarging thermal frames; 05
  self-training; 06 SigLIP 2 with LoRA; 07 self-supervised pretraining.
- **Records:** [01](docs/milestones/trusted-ground.md),
  [02](docs/milestones/off-the-shelf-bar.md),
  [03](milestones/03-show-what-we-have.md),
  [04](milestones/04-see-more-detail.md),
  [05](milestones/05-learn-without-labels.md). Illustrated explainers, private to
  the owner: [03](https://claude.ai/artifact/1MRPEwMocDkhXkMgP1CEpv),
  [04](https://claude.ai/artifact/GhLyua8aKJLdNHGFudKsd2).
- **Parked:** using both cameras together, a whole flight end to end, video
  models, running on the drone. Each returns only as a question with a stop
  line. The review behind this plan is on #321.

## Freedom and limits

- **No approval needed:** code, tests, reviews, laptop runs (Apple M4, 24 GB)
  under 30 minutes, and free GPU hours, inside an approved milestone.
- **Always the owner's call:** spending, deleting, publishing, and starting a
  milestone that is not `approved`. 06 and 07 are approved to
  run in turn; their spending is not.
- **GPU:** Kaggle first, Modal as the fallback (decided 2026-12-18). The AWS
  SageMaker GPU quota is 0, so the SageMaker launcher is parked.
- **Budget:** nothing is approved. Milestone 06 may ask for up to EUR 30. A request
  states what the laptop showed, what the run adds, and its cost. Limits per run
  and month are in `CLAUDE.md`.

## Versions

Version 1 was agreed on 2026-12-24. Versions 2 and 3 are a draft outline. Only version 1 is planned in milestones; version 2 is planned when
version 1's results are in.

| Version | The question | Finished when |
|---|---|---|
| **1: prove it** (now) | Can a tool find people with few hand-drawn labels? | Its [Done](#done) section is met |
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
  done, what is next, what is blocked. Update the project page.
- **The board** is the org board "Portfolio" (project 15), as the domain
  rules set it out: issue types, org labels, one Milestone issue per
  milestone file with its work as sub-issues. Here: one experiment and one
  support task in progress at a time.
- **Status and decisions** live in `status/project-page.json`, which the project
  page is drawn from. Decisions waiting on the owner are listed there, each
  with options, a default and a date.
- **Tooling and process work** goes on the one "Meta" issue. While a milestone
  is live it never takes the experiment's place, and no tooling pilot runs
  here.
- **Roles:** the owner sets direction, approves milestones and spend, and
  writes the Log expectation lines and the Owner section. Claude agents do the
  engineering.
