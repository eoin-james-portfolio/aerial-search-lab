# Find people in drone footage with few labels

**Board item:** [#428](https://github.com/eoin-james-portfolio/aerial-search-lab/issues/428)

"Labels" are boxes drawn around people by hand. "Found" is the share of labelled people
the model marks. A "false alarm" is a mark on something that is not a person. A "place"
is one filming location, on every day it was filmed. WiSARD is a public set of search and
rescue drone footage from the University of Washington. FHL is one of its places. Modal is
the service that rents out graphics processors (GPUs).

**State:** approved on 2026-12-25: the goals, the route, the test and all six milestones.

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
Every percentage and count in this plan is a starting guess, looked at once more after
milestone 2. A milestone is done when it has its answer, whether or not a target is hit.

| Goal | Target | Minimum | Why this target | Measured how | Status |
|---|---|---|---|---|---|
| Finding people with few labels | As many as the simple detector finds when trained on every label | Half of that gap closed | Few labels would then do the work of thousands. The minimum is a guess | People found at 1 false alarm per picture, mean of four places and three repeats | agreed 2026-12-25 |
| Keeping false alarms rare | 40% of people found | 30% | A guess. Rare alarms keep the reviewer's trust | People found at 1 false alarm per 10 pictures, same test | agreed 2026-12-25 |
| Working at the hardest place | 45% found in colour, 30% in heat | 35% in colour, 20% in heat | A guess. An average hides a place where the model fails | People found at 1 false alarm per picture, at the place where the simple detector does worst in milestone 2. The model's own worst place is shown beside it | agreed 2026-12-25 |
| Learning from unlabelled footage | Yes: it is a win, as defined under Route | A clear answer: a win or no win | It is the main idea being tested, and "no" is a useful answer | The same model with and without the unlabelled footage | agreed 2026-12-25 |
| Someone else can use the tool | 3 of 3 tries, each within 15 minutes | 3 of 3 tries, with no time limit | A guess. Long enough to install it and mark a one-minute clip | Three fresh starts from the written instructions alone, on a laptop with 24 GB of memory | agreed 2026-12-25 |

## Done

**Finished when**

- Goals 1 to 4 have a final value for each camera beside their targets, hit or missed. Where
  a camera left or a trial stopped, the value is "Not reached", with the reason.
- Every version that got a full check-up score has been scored once on the hidden places,
  and both scores are reported side by side.
- The tool marks people in a clip it has never seen, and a recording shows it.
- The write-up says what worked, what failed and why.

**Ends early if**

- Neither DINOv2 version is a win over the simple detector, on either camera. Milestone 5
  is then skipped. The hidden-place test, the tool with the best model so far, and the write-up are still finished, and the
  findings shape version 1.5.
- Both cameras leave the comparison in milestone 1 or 2. The reason is written up, and a
  different dataset or question is proposed.

There is no end date. A milestone starts when the one before it finishes.

## Expectations

- **Hard parts:** people a few pixels wide; heat pictures where the ground is as warm as a
  person; a pretrained model that reads pictures in 14-pixel squares.
- **What may not work:** learning from unlabelled footage. No published test of this method
  for finding people in drone footage was found, and the nearest success was small.
- **Weakest part of the plan:** heat. Only about 1,100 WiSARD heat pictures come from places
  that are free for learning, so heat relies on public datasets. Only two hidden places have
  heat footage. Airfield was looked at closely while matching the two cameras, though no
  saved run trained on it or scored it, so Karen is the cleaner of the two and each is
  reported separately.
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

**How choices are made:** small trials, fixes, and each version's alert level (how sure the
model must be before it marks something) use the tuning pictures only. A check-up place is
scored once for each finished version. The one exception is milestone 2, which may score
the simple detector a second time on smaller few-label sets.

**A win** needs all of: at least 5 more people found per 100 on average, at 1 false alarm
per picture; better at 3 of the 4 check-up places; ahead on average in each of the three
repeats. Anything else is "no win shown". Version 2 is compared with 1, and version 3 with
both 2 and 1.

**Shown beside every score:** each place on its own at both false alarm levels, people found
by size, clips where nobody was found although people were there, false alarms per minute, time per picture on the laptop, and model size.

**For the hidden places,** each version is trained again with its fixed recipe, on few-label
pictures drawn from all four check-up places, three repeats. The mean and spread are
reported. The best model from milestone 5 counts as a fourth version.

| Job | Places | Rule |
|---|---|---|
| Check-up | Mt Erie, Carnation, FHL, Baker | Each is the test in turn, and is then kept out of training |
| Hidden until the end | Karen, Airfield, Everson, Mission (heat: Karen, Airfield) | No training, tuning or scores before milestone 6. Labels are checked by eye in milestone 1 |
| Unlabelled learning | Skookum Creek, Bellingham, Sudden Valley, Hannegan, plus public datasets with open licences: SARD, NOMAD, RGBTDronePerson, POP | No check-up or hidden place, so one long training run per camera serves every test |

**Colour goes first.** Milestones 3 and 4 run for colour, then for heat, then milestone 5
starts.

**If the timings in milestone 2 show that the plan does not fit the free credit,** colour
runs first, milestone 5 starts with colour instead of waiting for heat, a request for more gives the measured cost, and work that fits carries on. The
number of places and repeats is not cut, because that would weaken the test.

| Not picked | Why |
|---|---|
| Large model only re-scores the simple detector's marks | Cannot find anyone the simple detector missed. It may be one of the fixes in milestone 5 |
| Ready-made detector, fine-tuned with few labels | Leaves out learning from unlabelled footage, which is a purpose of the project |
| Detector labels the footage and learns from its own guesses | Tried before this plan, with no clear gain on either camera |

## Milestones

| # | Name | The question | What happens | What it shows | Goal it should move | Done when | Stops if | Status |
|---|---|---|---|---|---|---|---|---|
| 1 | Sort the footage into learning and testing places, and check the labels | Which places does the model learn from, which test it, and are the labels right? | Give every place one job, draw the few-label sets, and check labels and scoring | A map of places by job, and pictures with their boxes | None | Every place has one job and code refuses to mix them; 200 random pictures per camera are checked by eye; scoring equals 20 pictures counted by hand; the few-label sets are fixed; the public datasets are downloaded, their licences read again and their heat pictures counted; an independent reviewer passes the scoring and sorting code | Per camera: over 10% of people in those 200 pictures are missed or wrongly boxed, and a fresh sample after removing the worst clips is still over 10% | done |
| 2 | Build a tool that marks people in a drone clip | How many people does a simple detector find? | Train a small, ordinary detector with few labels and with every label, and put it in a simple tool | The first marked clip, and the score to beat | Finding people with few labels; Keeping false alarms rare; Working at the hardest place | A clip goes in and comes back marked; both cameras are scored at four places, three repeats; the hardest place is named; one run of each kind of training is timed, including a short DINOv2 run on unlabelled footage; DINOv2 is timed on the laptop | Per camera: every label finds under 5 more people per 100 than few labels, even after drawing smaller few-label sets once. That camera then leaves the comparison | done |
| 3 | Swap in a large pretrained model | Does DINOv2 find more people from the same few labels? | Fine-tune DINOv2 on the same labelled pictures and put it in the tool | The same clip side by side: simple detector and DINOv2 | Finding people with few labels; Working at the hardest place | Per camera: a win or no win against the simple detector, or the small trial's stop is recorded | Per camera: a small trial at two places finds no more people than the simple detector, after one change. DINOv2 still goes on to 4 | live |
| 4 | Teach it from footage nobody labelled | Does studying unlabelled footage first find more people? | Let DINOv2 study unlabelled drone pictures, then repeat the same fine-tuning | Who it now finds that it missed before | Learning from unlabelled footage; Finding people with few labels | Per camera: a win or no win against milestone 3's model and against the simple detector, or the small trial's stop is recorded | Per camera: a small trial at two places finds no more people than milestone 3's model, after one change. Heat is not run if milestone 1 finds no usable public heat pictures | approved |
| 5 | Cut the false alarms | Can it stop marking rocks and dogs without losing people? | Try up to three fixes, listed before the first one runs, and choose on the tuning pictures only | False alarms and people found, before and after | Keeping false alarms rare; Working at the hardest place | The best model per camera is chosen, its alert level is fixed, and it is scored once at the four check-up places | The listed fixes all fail to help on the tuning pictures. The best earlier model is then used | approved |
| 6 | Test it on places it has never seen, and record a demo | Does it hold up at places it has never seen? | Score every version once on the hidden places, then finish the tool and the write-up | Final scores, a demo recording, and what worked and what did not | Finding people with few labels; Keeping false alarms rare; Learning from unlabelled footage; Someone else can use the tool | The model for the tool and every setting are fixed before the test, here if milestone 5 was skipped; every version with a full check-up score is scored once, whatever the result; the tool is tried three times from its instructions; the recording and write-up exist | A hidden place turns out to have been trained on, tuned on or scored earlier. Its score is then reported as not hidden, and the rest is finished | approved |

Each milestone gets its own file in `milestones/few-labels/` before it starts, with the
exact test, steps, log and result.

## Freedom and limits

- **No approval needed:** experiments, fixes, tools, downloads of
  the open datasets named above, laptop runs, Kaggle's free GPU hours, and GPU time inside the
  free $30 monthly Modal credit, which other projects share.
- **Always asked first:** spending beyond the free credit, deleting, and publishing. A
  request for more GPU time says what it buys, what was already tried and the measured cost.
- **When the free credit runs out,** work that does not need it carries on.

## Changes

| Date | What | Before | After | Why | State |
|---|---|---|---|---|---|
| 2026-12-26 | Milestone 2, when a camera's gap is under 5 | Draw smaller few-label sets once, then drop the camera | First repeat its every-label runs at 3,000 steps and report both gaps | The lengths chosen show a model only 4% to 16% of the every-label tiles, so the gap may look smaller than it is | Overtaken 2026-12-29: both gaps are reported and no camera is dropped |
| 2026-12-26 | Milestone 3, when DINOv2 fails its small trial twice | Stop that camera's DINOv2 runs | First train both detectors without one training place at a time, score them there, and stop only if DINOv2 gains nothing there either | The trial's pictures come from the places trained on, so it cannot show a gain at a new place | Withdrawn 2026-12-29, replaced by the proposal below |
| 2026-12-26 | Milestone 4, how often DINOv2 studies the unlabelled footage | One long run per camera | Three shorter runs per camera, one for each repeat | One lucky run could decide the result, and every result here has to hold over three repeats | Proposed |
| 2026-12-27 | Milestone 2, a camera that stays in only because of smaller few-label sets | Not said | Later milestones use 30 labelled pictures for that camera, in place of 60 | With 60, every label adds too little for a better detector to show a gain | Withdrawn 2026-12-29: the smaller sets are not drawn |
| 2026-12-29 | Milestone 2, smaller few-label sets | Draw them once before a camera leaves | Do not draw them. Close the milestone and keep both cameras in | More labels helping a small detector says little about a better model, and colour's result would hang on 0.04 people per 100. Proposed after the scores were seen; it keeps in two cameras that are under the line | Agreed 2026-12-29 |
| 2026-12-29 | Milestone 3, colour's small trial | Can stop colour's DINOv2 runs | Only picks the training length. The four check-up places decide | The trial's pictures come from places the model trained on, so it cannot show a gain at a new place | Proposed |
| 2026-12-29 | GPU time | Modal's free $30 a month, and Kaggle's free hours for milestone 2 only | Also Kaggle's free hours for the whole initiative | Modal's credit for December is used up and DINOv2's code is ready | Agreed 2026-12-29 |
| 2026-12-30 | Milestone 6, what counts as a pass at the hidden places | No pass mark: every version is scored once, whatever the result | Per camera: the best version finds at least 5 more people per 100 than the simple detector with the same few labels, averaged over the camera's hidden places, at 1 false alarm per picture. Every version is still scored once and reported | Without a mark, any score could be called a success. It is the margin already used at the check-up places | Proposed |
