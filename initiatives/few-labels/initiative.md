# Find people in drone footage with few labels

**Board item:** [#428](https://github.com/eoin-james-portfolio/aerial-search-lab/issues/428)

"Labels" are boxes drawn around people by hand. "Found" is the share of labelled people
the model marks. A "false alarm" is a mark on something that is not a person. A "place"
is one filming location, on every day it was filmed.

## Purpose

Build a model that finds people in drone footage for search and rescue, using lots of
footage and under 200 labelled pictures. It helps a person review recorded footage: it
points to where to look. A missed person is worse than a false alarm, but too many false
alarms and the reviewer stops trusting it.

The project teaches two things: how to fine-tune a large pretrained model, and how to
learn from footage nobody has labelled. It is run like a product, so it ends in a tool
that marks people in a drone clip and a plain write-up of what worked, what failed and why.

**Builds towards:** a drone simulation, then use closer to the real world.

**Before this:** earlier milestones in `project.md` built a scoring method, a simple
detector and a self-labelling trial that did not help enough. The plan below is written as
if none of it existed. Earlier code, data and results are reused only where they pass the
new milestone's own check; nothing counts as done because it already exists.

## Goals

Goals 1 to 4 are scored separately for colour and heat, at the four check-up places.
The percentages are guesses, looked at once more after milestone 2.

| Goal | Target | Minimum | Why this target | Measured how | Status |
|---|---|---|---|---|---|
| Finding people with few labels | As many as the simple detector finds when trained on every label | Half of that gap closed | Few labels would then do the work of thousands | People found at 1 false alarm per picture, mean of four places and three repeats | draft |
| Keeping false alarms rare | 40% of people found | 30% | A guess. Rare alarms keep the reviewer's trust | People found at 1 false alarm per 10 pictures, same test | draft |
| Working at the hardest place | 45% found in colour, 30% in heat | 35% in colour, 20% in heat | A guess. An average hides a place where the model fails | People found at 1 false alarm per picture, at the place where the simple detector does worst in milestone 2 | draft |
| Learning from unlabelled footage | Yes: it is a win, as defined under Route | A clear answer: a win or no win | It is the main idea being tested, and "no" is a useful answer | The same model with and without the unlabelled footage | draft |
| Someone else can use the tool | 3 of 3 tries, each within 15 minutes | 3 of 3 tries, with no time limit | A guess. Long enough to install it and mark a one-minute clip | Three fresh starts from the written instructions alone, on a laptop with 24 GB of memory | draft |

## Done

**Finished when**

- Goals 1 to 4 have a final value for each camera beside their targets, hit or missed.
- Every version has been scored once on the hidden places, and the result is reported
  beside the check-up scores.
- The tool marks people in a clip it has never seen, and a recording shows it.
- The write-up says what worked, what failed and why.

**Ends early if**

- Neither the fine-tuned pretrained model nor the unlabelled footage is a win over the
  simple detector, on either camera. Milestone 5 is then skipped. The hidden-place test,
  the tool with the best model so far, and the write-up are still finished, and the
  findings shape version 1.5.

There is no end date. A milestone starts when the one before it finishes.

## Expectations

- **Hard parts:** people a few pixels wide; heat pictures where the ground is as warm as a
  person; a pretrained model that reads pictures in 14-pixel squares.
- **What may not work:** learning from unlabelled footage. No published test of this method
  for finding people in drone footage was found, and the nearest success was small.
- **Weakest part of the plan:** heat. Only about 1,100 WiSARD heat pictures come from places
  that are free for learning, so heat relies on public datasets. Only two hidden places have
  heat footage, and one of them, Airfield, was studied while matching the two cameras.
- **What the test cannot show:** results in other countries, seasons or cameras.
- **Out of scope:** both cameras together, running on the drone, simulation, real flights,
  and a certified safety product.

## Route

Approved 2026-12-25. DINOv2, a large model that learned from millions of ordinary photos
without labels, keeps learning in the same way from unlabelled drone footage. It is then
fine-tuned to find people with few labelled pictures, and put into the tool.

Three versions are compared: **(1)** a simple detector, **(2)** DINOv2 fine-tuned, and
**(3)** DINOv2 that studied unlabelled footage first, then was fine-tuned the same way.

**Kept the same for all three:** the labelled pictures, the picture size, the pictures used
for tuning and the number of tuning tries. Each of the three repeats draws different
labelled pictures, the same draw for every version. Training and tuning pictures together
stay under 200.

**A win** needs all of: at least 5 more people found per 100 on average, at 1 false alarm
per picture; better at 3 of the 4 check-up places; ahead on average in each of the three
repeats. Anything else is "no win shown".

| Job | Places | Rule |
|---|---|---|
| Check-up | Mt Erie, Carnation, FHL, Baker | Each is the test in turn, and is then kept out of training |
| Hidden until the end | Karen, Airfield, Everson, Mission (heat: Karen, Airfield) | No training, tuning or scores before milestone 6. Labels may be checked by eye |
| Unlabelled learning | Skookum Creek, Bellingham, Sudden Valley, Hannegan, plus public datasets with open licences: SARD, NOMAD, RGBTDronePerson, POP | No check-up or hidden place, so one long training run per camera serves every test |

**Colour goes first.** Milestones 3 and 4 run for colour, then for heat, then milestone 5
starts. If heat would exceed the free credit, a request gives the measured cost, and
milestone 5 starts with colour.

| Not picked | Why |
|---|---|
| Large model only re-scores the simple detector's marks | Cannot find anyone the simple detector missed. It may be one of the fixes in milestone 5 |
| Ready-made detector, fine-tuned with few labels | Leaves out learning from unlabelled footage, which is a purpose of the project |
| Detector labels the footage and learns from its own guesses | Tried before this plan, with no clear gain on either camera |

## Milestones

| # | Name | The question | What is done | What there is to see | Goal it should move | Done when | Stops if | When | Status |
|---|---|---|---|---|---|---|---|---|---|
| 1 | Sort the footage and check the labels | Which places does the model learn from, which test it, and are the labels right? | Give every place one job, draw the few-label sets, and check labels and scoring | A map of places by job, and pictures with their boxes | None | Every place has one job and code refuses to mix them; 200 random pictures per camera are checked by eye; scoring matches 20 pictures counted by hand; an independent reviewer passes the scoring and sorting code | Per camera: over 10% of people in those 200 pictures are missed or wrongly boxed, and removing the bad clips does not fix it | First | proposed |
| 2 | Build a tool that marks people in a drone clip | How many people does a simple detector find? | Train a small, ordinary detector with few labels and with every label, and put it in a simple tool | The first marked clip, and the score to beat | Finding people with few labels; Keeping false alarms rare; Working at the hardest place | A clip goes in and comes back marked; both cameras are scored at four places, three repeats; the hardest place is named; one run of each kind of training, including a short one on unlabelled footage, is timed | Per camera: every label finds under 5 more people per 100 than few labels, even after cutting the few labels once. That camera then leaves the comparison | After 1 | proposed |
| 3 | Swap in a large pretrained model | Does DINOv2 find more people from the same few labels? | Fine-tune DINOv2 on the same labelled pictures and put it in the tool | The same clip side by side: simple detector and DINOv2 | Finding people with few labels; Working at the hardest place | Per camera: a win or no win against the simple detector, or the small trial's stop is recorded | Per camera: a small trial at two places finds no more people than the simple detector, after one change. DINOv2 still goes on to 4 | After 2 | proposed |
| 4 | Teach it from footage nobody labelled | Does studying unlabelled footage first find more people? | Let DINOv2 study unlabelled drone pictures, then repeat the same fine-tuning | Who it now finds that it missed before | Learning from unlabelled footage; Finding people with few labels | Per camera: a win or no win against milestone 3's model, or the small trial's stop is recorded | Per camera: a small trial at two places finds no more people than milestone 3's model, after one change | After 3 | proposed |
| 5 | Cut the false alarms | Can it stop marking rocks and dogs without losing people? | Try up to three fixes, listed before the first one runs, and choose on the tuning pictures only | False alarms and people found, before and after | Keeping false alarms rare; Working at the hardest place | The best model per camera is chosen, its alert level is fixed, and it is scored once at the four check-up places | None of the listed fixes helps on the tuning pictures. The best earlier model is then used | After 4 | proposed |
| 6 | Test it on new places and show it off | Does it hold up at places it has never seen? | Score every version once on the hidden places, then finish the tool and the write-up | Final scores, a demo recording, and what worked and what did not | Finding people with few labels; Keeping false alarms rare; Learning from unlabelled footage; Someone else can use the tool | All settings are fixed before the test; every version is scored once, whatever the result; the tool passes 3 of 3 tries; the recording and write-up exist | A hidden place turns out to have been used earlier. Its score is then reported as not hidden, and the rest is finished | After 5 | proposed |

Each milestone gets its own file in `milestones/few-labels/` before it starts, with the
exact test, steps, log and result.

## Freedom and limits

- **No approval needed** once this plan is approved: experiments, fixes, tools, downloads of
  the open datasets named above, laptop runs, and GPU time inside the free $30 monthly
  Modal credit, which other projects share.
- **Always asked first:** spending beyond the free credit, deleting, and publishing. A
  request for more GPU time says what it buys, what was already tried and the measured cost.
- **When the free credit runs out,** work that does not need it carries on.

## Changes

None yet.
