# 05 Learn without labels

**Answered** (2026-12-25): no, for both cameras. Finished; part of the [archived plan](../docs/archive/plan-2026-12/plan.md). Tasks: [#372](https://github.com/eoin-james-portfolio/aerial-search-lab/issues/372).

## In plain words

| | |
|---|---|
| **The question** | Can the tool teach itself from footage nobody has labelled? |
| **Why it matters** | Footage is plentiful and hand-drawn boxes are not. This is the first direct test of the project's main idea. |
| **How** | The tool learns from the few labelled pictures, draws its own boxes on the rest, then learns again from both. |
| **What could go wrong** | It misses tiny people, so it may teach itself that they are background. |
| **What it will show** | A yes or no, with the gain in score, and how far that is from having every label. |
| **Success** | A clear gain at three of the four sites, repeated three times, over a version given the same amount of training but only the few labels. |
| **Stops if** | Having every label barely helps. Then self-made labels cannot help either. |
| **Cost** | Free GPU hours, and Modal's free monthly credit. |
| **Needed from the owner** | At the end, three lines on what was learned. The expectation line is in the Log. |

| Step | Output | Status |
|---|---|---|
| 1. Is there room? | Score with a tenth of the labels against all of them | **done: too little**, both cameras stop |
| 1b. Is there room at 1% of the labels? | The same check with 30 to 70 labelled pictures | **done: yes**, both cameras go on |
| 2. Are the self-made boxes good? | Share that are right, and share of people they miss | **done: right but few**, tiny people mostly missed |
| 3. Small trial with each camera | Go or stop | heat: **go**, by a hair; colour: **stop**, after its one change |
| 4. Full comparison | The gain at each site | heat: **no**, no site gains enough; colour: not run, stopped at step 3 |

---

The rest is the technical detail.

## Claim

**Amended 2026-12-23, before any run at 1%.** Step 1 stopped the plan at 10% of
labels (see Result). From step 1b on, read **1% for 10%** in the claim, in arms A,
B and C, and in the stop lines, and "step 1" as "step 1b" in Kill. Arm A at 1% (300
steps) is the detector that makes the labels. Arm D and every number in the lines
stay the same. The text below is the original, kept for the record.

At 10% of labels, one round of self-training lifts tiled `ap_iou25` by at least
0.05 over the same detector trained on labels only for the same number of
steps, in at least 3 of the 4 folds, on the mean of 3 seeds. RGB and thermal are
separate claims with the same line.

## Baseline

Four arms, all with milestone 04's tiled input (thermal enlarged 2 times):

| Arm | Labels | Purpose |
|---|---|---|
| A | 10%, 300 steps | Milestone 04's detector, the score to beat |
| B | 10%, the student's steps and augmentation | Shows what longer training gives by itself. **The claim is measured against this arm** |
| C | 10% plus self-made labels on the rest | Self-training |
| D | 100%, the student's steps | The ceiling |

Arm B matters because in STAC
([Sohn et al., 2020](https://arxiv.org/abs/2005.04757)), at 10% of COCO labels,
strong augmentation alone gave about half of the total gain (23.86 to 26.18,
against 28.64 AP with self-made labels).

## Measured how

- **Method:** the simplest version first. Arm A's detector labels the remaining
  training frames once; a new detector is trained from the COCO weights on both
  sets, half of each batch from each. No moving-average teacher.
- **Unlabelled frames:** training site-days only, never the test site or the
  validation frames.
- **Uncertain guesses:** a region with a guess below the threshold is left out of
  the loss, so a possible person is not taught as background.
- **Threshold:** chosen on the validation split, before any test score is read.
  Published values run from 0.7 to 0.9, for larger objects.
- **Step 2** compares the self-made boxes with the hidden true labels. It is a
  diagnosis; nothing is tuned on it.
- Seeds 7, 8 and 9, every fold. `ap_iou50` beside every `ap_iou25`, recall by
  person size, and recall at 0.1 as well as 1 false alarm per image.
- Speed per frame and model size are recorded for the first time.

## How the self-made labels are checked

Self-training goes wrong quietly: the training loss can fall while the tool
learns the wrong thing. Each risk therefore has its own check.

| What could go wrong | How it would show | Guard |
|---|---|---|
| It learns the wrong object, such as an animal or a rock | Step 2: the share of its boxes with no true person in them, with pictures of the most confident wrong ones | Only confident guesses are used |
| It misses tiny people and learns they are background | Step 2: the share of true people it misses, by size. Step 3: recall under 32 px | Doubtful regions are left out of training |
| It repeats its own mistakes ([Arazo et al., 2019](https://arxiv.org/abs/1908.02983)) | Arm C no better than arm B | Real labels fill half of every batch; one round only |
| The gain comes from training longer, not from the new labels | Arm B gains as much as arm C | The claim is measured against arm B |
| It suits familiar places only | A gain on training sites but not on the test site | The test site is never used in training |

- **Two separate tests.** The hidden 90% of WiSARD's labels show whether the
  self-made boxes are right. The test site shows whether the detector improved.
- **A real team has no hidden labels.** It would check a small random sample of
  the self-made boxes by hand. The explainer covers this.
- **WiSARD misses some people too** (about 1.0% in RGB and 5.7% in thermal, on a
  sample), so some "wrong" boxes are right. The most confident ones are looked at.

## Kill

- **No room:** if D beats B by under 0.05 on the mean of the folds, that camera
  stops at step 1.
- **Trial:** if C gains under 0.02 over B on the trial fold (RGB FHL, thermal
  MtErie, 3 seeds; RGB Carnation and thermal FHL until 2026-12-23), that camera stops.
- **Harm:** if recall of people under 32 px falls in the trial, one change is
  allowed (the threshold or the ignored regions), then stop.

## End date

2027-01-05.

## Deliverable

The comparison table with ranges, pictures of right and wrong self-made labels,
a one-command reproduce, and an explainer (`docs/stepping-stones.md`). The
explainer includes a walkthrough of the model (what is pretrained, what is
trained) and of semi-supervised learning as an engineer would run it: the steps,
the checks above, and what to consider on another problem.

## Known limits before starting

- The 10% of labels are blocks of 10 consecutive frames, taken across the
  training clips. Most unlabelled frames are therefore from flights that are
  partly labelled, which is easier than footage from a new place.
- The published gains are on COCO photographs with long training. No result was
  found for thermal drone footage or for WiSARD.

## Log

Newest first.

- 2026-12-25 · **Colour camera: stop. The milestone is answered: no, for both cameras
  (#396).** With the one change, C minus B on RGB FHL is +0.039, -0.027 and +0.010
  `ap_iou25` (seeds 7, 8, 9), mean **+0.007** against a line of 0.02, and recall under
  32 px falls from 7.1% to 5.9%. Both lines fail. A separate scorer agrees on every
  number. The first version of arm C gained more (+0.049) and stopped on a fall of 0.1
  points; whether to test it at all four folds anyway is the owner's call, since the
  rule says no. Numbers and the likely reason: Result, step 3. Next: the owner's three
  lines, and milestone 06's preparation. Blocked: nothing.
- 2026-12-25 · **Heat camera, all four sites: no (#421).** Self-training gains 0.05 at
  none of the four folds; the claim needed three. Mean change -0.021 `ap_iou25`, and
  FHL loses about 0.09 on every seed. The heat camera is finished in this milestone;
  the one change allowed above is for colour only. Numbers, limits and the likely
  reason are under Result, step 4. Next: the changed colour trial. Blocked: nothing.
- 2026-12-25 · **Trial scores checked independently: no difference (#396).** A separate
  scorer, written from scratch, gives the same `ap_iou25`, `ap_iou50` and recall under
  32 px for all 18 runs. Run records, hashes and site-days show no fault.
  **95% ranges for the mean gain in `ap_iou25`**, resampling blocks of 50 test frames:
  heat -0.007 to 0.053, colour 0.030 to 0.070. Heat therefore passes the trial's line
  without showing a real gain, and without clip 0003 its gain is -0.004. Colour rests
  on clip 0407: without it the gain is 0.011.
  **A new warning for colour:** at 0.1 false alarms per image, people under 32 px found
  over the three seeds fall from 128 (B) to 50 (C). No line was set there; step 4
  reports it.
- 2026-12-25 · **Colour camera: one change, then a last trial (#396, #419).** RGB FHL,
  C minus B, `ap_iou25`: +0.087, +0.039 and +0.020 (seeds 7, 8, 9), mean **+0.049**;
  `ap_iou50` +0.052. Recall under 32 px at 1 false alarm per image falls by 0.1 points
  (7.1% to 7.0%), so the harm line allows one change. The fall is far smaller than the
  spread between seeds, but the line says any fall, so it is applied as written.
  **Why, on validation frames only:** no person under 32 px gets a self-made box, and
  82 to 85% of them lie where the tool is taught "background" (people over 32 px: 35 to
  38%). **The change, fixed before its runs:** on self-labelled tiles, regions up
  to 32 px without a self-made box are left out of the loss. The labelled half of each
  batch still teaches small background.
  **Rule:** same fold, seeds and lines against the same arm B. A gain under 0.02, or
  any fall in recall under 32 px, stops the colour camera. It is a second look at
  the same test site, so a pass allows step 4 and proves nothing by itself. Step 4
  then uses the changed version at all four folds. Heat passed without the change
  and keeps the first version.
  Next: the three changed runs. Blocked: nothing.
- 2026-12-25 · **Heat camera: go, by the smallest of margins (#396).** Thermal MtErie,
  C minus B, `ap_iou25`: -0.012, +0.035 and +0.041 (seeds 7, 8, 9), mean **+0.021**
  against a line of 0.02. `ap_iou50` does not gain (mean -0.004). Recall under 32 px
  at 1 false alarm per image rises 1.3 points, so the harm line holds. This allows
  step 4; it is not evidence for the claim, whose line is 0.05.
  **Kaggle and Modal agree byte for byte:** arm B, seeds 8 and 9, gives the same
  predictions on both, so runs from either can be compared (#417).
  Step 4 has started for thermal at the other three folds. The separate check of the
  numbers is still to come.
  Next: the verdict for RGB. Blocked: nothing.
- 2026-12-24 · **Seeds 8 and 9 move to Modal instead of waiting for Kaggle's hours
  (#396, #417).** Same GPU type (Tesla T4), commit (`d3b1d19`), packages and footage
  checksums. Arm B for these seeds was trained on Kaggle, so it runs again on Modal.
  **Fixed before either seed ran:** the go or stop is read on pairs from one machine
  (seed 7 Kaggle, seeds 8 and 9 Modal); the reading with Kaggle's arm B is reported
  beside it; the two services' arm B runs are compared, and a gap over 0.02
  `ap_iou25` on a seed is reported as a machine effect.
  Later GPU runs also use Modal; Kaggle's hours are left to Kaggle projects.
  Next: the runs, then the script's verdict. Blocked: nothing.
- 2026-12-24 · **The go or stop is now a script, `tools/self_training_verdict.py`,
  written before seeds 8 and 9 run (#396).** It re-scores every run from its saved
  predictions, refuses a missing seed, an unclean run or arms that differ in more than
  the self-made labels, then applies the Kill lines to the mean of the three seeds.
  **The harm line had no exact reading, so it is fixed here:** recall of people under
  32 px at 1 false alarm per image, C minus B, mean of three seeds; any fall means
  `change`. A gain under 0.02 is a stop whatever the recall. Seed 7 had been seen when
  this was chosen: its recall rose in RGB and fell in thermal.
  A fresh reviewer altered real runs 17 ways and broke the rule 18 ways;
  the gaps found in the input checks and tests are closed.
  Also seen on seed 7: each run keeps its best of six checkpoints on 100 validation
  frames, and RGB arm B kept step 100 of 600. In thermal, arm C trails arm B on
  validation at every checkpoint (0.458 against 0.539 at step 600).
  Next: seeds 8 and 9 after the 2026-12-26 refresh. Blocked: free GPU hours until then.
- 2026-12-23 · **Trial, seed 7 of 3: the pipeline works on a GPU; no go or stop yet
  (#396).** Runs at `d3b1d19`, clean. Both labellers are the same models as step 2's.

  | Seed 7, `ap_iou25` / `ap_iou50` | Labeller (A, 300 steps) | Labels only (B, 600) | Self-made labels (C, 600) | C minus B, `ap_iou25` |
  |---|---|---|---|---|
  | RGB FHL | 0.206 / 0.134 | 0.165 / 0.105 | 0.252 / 0.178 | +0.087 |
  | Thermal MtErie | 0.452 / 0.238 | 0.471 / 0.270 | 0.459 / 0.233 | -0.012 |

  Recall under 32 px at one false alarm per image, B then C: RGB 4.4% and 7.2%,
  thermal 46.6% and 44.5%. In RGB the labeller also beats B, so about half of the gain
  over B (0.041 of 0.087) is there before any self-made label is used; B's seed 7 is
  also below its three-seed mean of 0.198. Not yet recomputed independently.
  Next: seeds 8 and 9 after the 2026-12-26 refresh, then the check and the 0.02 line.
  Blocked: free GPU hours until then.
- 2026-12-23 · **Trial folds approved by the owner: RGB FHL and thermal MtErie**,
  in place of RGB Carnation and thermal FHL. Written before any trial score was read.
  Seed 7 runs now in the free hours left this week (#396); seeds 8 and 9 follow the
  refresh on 2026-12-26. The 0.02 line is read on all three seeds, not on seed 7.
  Next: score seed 7 as a check of the pipeline. Blocked: nothing.
- 2026-12-23 · **Step 3 rules fixed before any run (#392).** Only the folds are open.
  Each seed trains its own labeller (arm A), then arm C from the COCO weights: 600
  steps, half of each batch labelled. Doubtful guesses (score 0.05 up to the cutoff)
  add no loss. No added augmentation in B or C, so B is step 1b's runs.
  **C against B is still the test.** C sees 2,400 labelled tiles and B 4,800, so C
  against its own labeller, which saw the same 2,400, is reported too. If C fails, a
  run with 8 labelled and 8 self-labelled tiles per batch is a diagnosis only.
  A fresh reviewer ran the code on the step 2 outputs: no leak. In RGB FHL, 14% of the
  people under 32 px on the tiles used are neither kept nor left out, so they are
  taught as background (thermal MtErie 7%). One Baker clip gives 85% of the RGB
  tiles and 69% of the thermal ones, so a pass says little about varied footage.
  Next: the trial, once Kaggle's hours refresh on 2026-12-26. Blocked: the folds.
- 2026-12-23 · **Step 2 result: the self-made boxes are mostly right, but few.** At
  the chosen cutoffs 88 to 99% are right in 7 of 8 runs, and they cover 13 to 29% of
  the people; thermal Baker is 60% right. Under 32 px they cover 1 to 2% in RGB. A
  fresh reviewer recalculated all 8 runs and found no difference and no leakage.
  **Trial folds, open for the owner:** the entry below suggested MtErie for both.
  That is withdrawn for RGB: no person in RGB MtErie is under 32 px, so the harm
  line could not be checked. Suggested now: **RGB FHL** (gain from all labels
  0.146; 2,975 of 7,466 people under 32 px) and **thermal MtErie** (0.228; 1,334 of
  1,824). Picked after seeing the room, so the trial is a go or stop, not evidence
  for the claim.
  **To fix before step 3 runs:** how a missed person is kept from being taught as
  background, since leaving out doubtful guesses covers only some of them; and
  second boxes on one person, common among the wrong ones.
  Next: build the step 3 training. Blocked: its runs, on the choice of folds.
- 2026-12-23 · **Step 1b result: both cameras go on.** All labels beat 1% of them
  by 0.188 (RGB) and 0.092 (thermal) mean `ap_iou25`, over the 0.05 line set before
  the runs. A fresh reviewer rescored all 48 outputs from their predictions and
  found no difference.
  **Step 2 fixed before any run (#387):** arm A at 1% (300 steps), every fold, seed
  7 only, because this step is a diagnosis. It labels every training frame outside
  the 1%. A box is right at IoU 0.25 or more with a person not already matched.
  The score cutoff is the lowest one at which 90% of the kept boxes are right on the
  100 validation frames that pick the step, with at least 20 boxes kept. If no cutoff
  reaches 90%, the best one is used and the miss is reported.
  **Open, for the owner:** the step 3 trial is set for RGB Carnation, where all the
  labels gain only 0.006, so it would fail its 0.02 line whatever self-training
  does. Suggested: run both trials on MtErie, which has the most room on both cameras.
  Next: the step 2 runs. Blocked: step 3, on that choice.
- 2026-12-23 · The owner chose the 1% test. **Step 1b fixed before any run:** arm
  B at 1% of labels, everything else as in step 1 (tiled, 600 steps, batch 8,
  every fold, seeds 7, 8 and 9), 24 runs. Arm D is not run again. **Same rule:** a
  camera stops if D beats B by under 0.05 mean `ap_iou25`; otherwise it goes on to
  step 2 at 1%. The claim, its 0.05 line and the other stop lines carry over to 1%.
  Known before the runs: 1% is 30 to 70 frames, in blocks of 10, from 2 to 6 of
  the 4 to 8 training clips, so some flights have no label at all. The step is still
  picked on 100 labelled validation frames, which the 1% does not count. More room
  is likely, from milestone 02, so passing says only that the test is worth running.
  Next: the runs. Blocked: nothing.
- 2026-12-23 · **Step 1 result: both cameras stop.** All labels beat a tenth of
  them by 0.034 (RGB) and 0.033 (thermal) mean `ap_iou25`, under the 0.05 line set
  before the runs. A fresh reviewer rescored every completed output from its
  predictions and found no difference. The two FHL jobs were repeated after #381;
  the six runs in them that had finished before gave the same predictions. Next:
  the owner chooses between a new test at 1% of labels, longer training, or
  milestone 06. Blocked: on that decision.
- 2026-12-23 · Step 1: 46 of 48 runs completed. Two FHL runs (RGB, 100%, seed 8;
  thermal, 10%, seed 9) stopped on a NaN loss. Cause: a batch in which no tile
  shows a person and the model proposes nothing, so the second stage's loss is
  0/0. Fixed (#381); only that case changes, so the 46 runs stand. The first
  Carnation job hit its 85 minute limit with an empty log; the same job then ran
  normally. Next: the two FHL jobs again, then the comparison. Blocked: nothing.
- 2026-12-22 · **Owner's expectation, before any result was read:** "I think the
  main reason this will work is because we already have a pre-trained image
  model. [...] It has pre-trained on the shapes, so it knows kind of the rough
  thing. [...] We're not starting from zero here. Pre-trained model into
  semi-supervised learning, I think, is a great start, and I think that is why we
  will get good results here, but not perfect results." Also expected: "so many
  issues", "a few iterations", and a risk that it learns the wrong object.
- 2026-12-22 · The Kaggle sign-in works again and the step 1 runs have started
  (#376). Added how the self-made labels are checked, and what the explainer must
  teach (#379). Next: the remaining step 1 runs. Blocked: nothing.
- 2026-12-22 · Approved by the owner and started. Milestones 03 and 04 are
  answered and wait only for their closing lines, so 05 does not wait for them.
  **Step 1 fixed before any run:** arms B and D, 600 steps, batch 8, every fold,
  seeds 7, 8 and 9, no added augmentation (it is built in step 3). 600 steps
  because half of a student batch is labelled, so the student sees as many
  labelled pictures as arm A does in 300. A camera stops here if D beats B by
  under 0.05 mean `ap_iou25`. Next: the runs, on Kaggle (#376). Blocked: the Kaggle
  sign-in expired before the first job started.
- 2026-12-22 · Drafted by Claude for the owner to approve. Nothing has run.

## Result

**Step 1: too little room, so the plan above stops for both cameras.** 48 runs,
600 steps, mean of seeds 7, 8 and 9, `ap_iou25` / `ap_iou50`; ± is the standard
deviation of the `ap_iou25` gain over seeds.

| Camera, test fold | B: 10% | D: 100% | Gain |
|---|---|---|---|
| RGB MtErie | 0.642 / 0.319 | 0.688 / 0.347 | +0.045 ± 0.036 / +0.028 |
| RGB Carnation | 0.519 / 0.345 | 0.505 / 0.358 | −0.014 ± 0.028 / +0.013 |
| RGB FHL | 0.310 / 0.202 | 0.344 / 0.230 | +0.034 ± 0.027 / +0.028 |
| RGB Baker | 0.662 / 0.589 | 0.730 / 0.667 | +0.068 ± 0.034 / +0.077 |
| **RGB mean** | 0.533 / 0.364 | 0.567 / 0.400 | **+0.034** / +0.037 |
| Thermal MtErie | 0.685 / 0.446 | 0.692 / 0.449 | +0.007 ± 0.026 / +0.004 |
| Thermal Carnation | 0.100 / 0.034 | 0.091 / 0.036 | −0.008 ± 0.023 / +0.002 |
| Thermal FHL | 0.400 / 0.318 | 0.389 / 0.297 | −0.011 ± 0.046 / −0.021 |
| Thermal Baker | 0.601 / 0.524 | 0.743 / 0.686 | +0.142 ± 0.050 / +0.162 |
| **Thermal mean** | 0.446 / 0.330 | 0.479 / 0.367 | **+0.033** / +0.037 |

**What it shows:** at 600 steps, a tenth of the labels spread over every flight
scores close to all of them.

**What it does not show:**

- **That labels do not help.** 600 steps see 4,800 tiles. Arm D has 21,538 to
  57,866, so it used 8 to 22% of them, only about 1 to 2.2 times as many different
  tiles as arm B, not 10 times.
- **That self-training fails.** It was not run.
- **A gain clearly under 0.05.** The 95% interval over the four folds is −0.021 to
  0.088 for RGB and −0.085 to 0.150 for thermal. The line was a stopping rule, not
  a proof.
- **An even thermal gain.** It all comes from Baker; the other three folds average
  −0.004.
- **The luck of the sample.** Every seed used the same 10% of frames.

**Reproduce:** `tools/kaggle_push.py <commit> <name> --plan milestone-05-room
--folds <fold> --seeds <seed>`, one job per fold and seed. The saved outputs are at
`6647c43`, except the 8 FHL runs of seeds 8 and 9, which are at `a82a8c8`.

**Step 1b: there is room at 1% of labels, so both cameras go on.** 24 new runs at
`714066f`, against step 1's arm D; same steps, seeds and table format.

| Camera, test fold | B: 1% | D: 100% | Gain |
|---|---|---|---|
| RGB MtErie | 0.385 / 0.161 | 0.688 / 0.347 | +0.303 ± 0.029 / +0.186 |
| RGB Carnation | 0.499 / 0.315 | 0.505 / 0.358 | +0.006 ± 0.006 / +0.043 |
| RGB FHL | 0.198 / 0.120 | 0.344 / 0.230 | +0.146 ± 0.014 / +0.110 |
| RGB Baker | 0.433 / 0.280 | 0.730 / 0.667 | +0.298 ± 0.041 / +0.386 |
| **RGB mean** | 0.379 / 0.219 | 0.567 / 0.400 | **+0.188** / +0.181 |
| Thermal MtErie | 0.464 / 0.252 | 0.692 / 0.449 | +0.228 ± 0.015 / +0.197 |
| Thermal Carnation | 0.110 / 0.034 | 0.091 / 0.036 | −0.019 ± 0.021 / +0.002 |
| Thermal FHL | 0.324 / 0.268 | 0.389 / 0.297 | +0.065 ± 0.049 / +0.029 |
| Thermal Baker | 0.647 / 0.578 | 0.743 / 0.686 | +0.096 ± 0.046 / +0.109 |
| **Thermal mean** | 0.386 / 0.283 | 0.479 / 0.367 | **+0.092** / +0.084 |

**What it does not show:**

- **That self-training works.** It was not run.
- **Room everywhere.** Carnation has none on either camera, so the claim (0.05 in 3
  of 4 folds) needs all three other folds. For thermal FHL that is 77% of the gap
  to all labels, so the thermal claim is barely reachable.
- **A certain gain.** The 95% interval over the four folds is −0.037 to 0.413 for RGB
  and −0.070 to 0.255 for thermal. Without MtErie the thermal gain is 0.047.
- **The luck of the sample.** Every seed used the same 1% of frames. Thermal Baker
  scores higher at 1% (0.647) than at 10% (0.601).
- **A cost of only 30 to 70 labelled frames.** The step is picked on 100 more.

**Reproduce:** as step 1, with `--plan milestone-05-room-1pct`.

**Step 2: the self-made boxes are mostly right, but miss most people.** 8 runs at
`41dc7fa`, seed 7, on every training frame outside the 1%, with the fold named
here held out. Right means IoU 0.25 or more with a person not already matched.

| Camera, held-out fold | Cutoff | Boxes kept | Right | People covered | Under 32 px |
|---|---|---|---|---|---|
| RGB MtErie | 0.890 | 3,496 | 88.0% | 18.6% | 1.5% |
| RGB Carnation | 0.940 * | 2,578 | 88.8% | 17.9% | 0.6% |
| RGB FHL | 0.985 | 1,500 | 90.5% | 12.6% | 1.5% |
| RGB Baker | 0.918 * | 2,831 | 91.9% | 18.8% | 2.0% |
| Thermal MtErie | 0.985 | 3,196 | 90.1% | 22.2% | 9.7% |
| Thermal Carnation | 0.908 | 3,759 | 92.7% | 26.7% | 8.0% |
| Thermal FHL | 0.993 | 1,926 | 98.8% | 28.5% | 2.1% |
| Thermal Baker | 0.536 * | 3,566 | 59.5% | 19.8% | 17.8% |

\* No cutoff reached 90% right on the validation frames, so the best one was used.

**The wrong boxes:** the most confident ones were looked at, up to four per clip.
Many are a second or partial box on a real person, and some are people WiSARD does
not label. The clear mistakes include dogs, a round object on grass, and one
stump-like object picked in frame after frame.

**What it does not show:**

- **That self-training works.** It was not run.
- **A firm cutoff.** Each rests on 20 to 41 validation boxes from 1 to 3 clips.
- **Even coverage.** With FHL held out, the clips without a label gave one box on
  each camera. Frames are consecutive, so the variety is less than the box count.
- **The luck of the sample.** One seed and one 1% sample.

**Reproduce:** as step 1, with `--plan milestone-05-labels` and seed 7, then
`tools/self_label_quality.py <run_dir>...`.

**Step 3, colour: the trial stops.** RGB FHL, seeds 7, 8 and 9, mean of seeds. Arm B
is step 1b's, the first arm C is at `d3b1d19` and the changed one at `069d7e1`. The two
trials' labellers gave identical predictions, so only the change differs.

| RGB FHL | `ap_iou25` / `ap_iou50` | Under 32 px, at 1 false alarm per image | Recall at 0.1 | Recall at 1 |
|---|---|---|---|---|
| B, labels only | 0.198 / 0.120 | 7.1% | 10.3% | 26.3% |
| C, first version | 0.247 / 0.172 | 7.0% | 14.7% | 31.1% |
| C, small regions left out | 0.205 / 0.140 | 5.9% | 13.1% | 26.3% |

- **The change against B:** 95% range -0.007 to 0.021 (blocks of 50 test frames, seeds
  fixed). **Against the first version:** worse on every seed, -0.055 to -0.030.
- **Why, most likely (looked at after the result):** without examples of small
  background, small false alarms take a larger share (47 to 57% of them before, 51 to
  79% after) and push larger people down the ranking.
- **What it does not show:** that the first version fails. It gained 0.049 at one fold,
  most of it from one clip, and stopped on a fall of 9 people found in 8,925. The rule
  was set before the runs and is kept.

**Reproduce:** `tools/modal_job.py --plans milestone-05-trial-small --camera rgb --fold
210924_FHL --seeds 7,8,9`, then `tools/self_training_verdict.py rgb 210924_FHL --changed`.

**Size and speed of the detector:** 18.9 million numbers (76 MB). One frame takes 1.3 s
in RGB (20 tiles) and 0.8 s in thermal (12 tiles, enlarged twice), as the median of 5 on
an Apple M4's processor with random pictures, without reading or merging.

**Step 4, heat: self-training does not help.** 12 pairs, seeds 7, 8 and 9 (#421). Arm C
and its labellers are at `d3b1d19`; arm B is step 1b's. `ap_iou25` / `ap_iou50`, mean of
seeds; ± is the standard deviation of the `ap_iou25` gain over seeds.

| Thermal fold | Labeller | B, labels only | C, self-trained | Gain | 95% range |
|---|---|---|---|---|---|
| MtErie | 0.460 / 0.242 | 0.464 / 0.252 | 0.485 / 0.248 | +0.021 ± 0.029 | -0.010 to 0.054 |
| Carnation | 0.053 / 0.023 | 0.110 / 0.034 | 0.072 / 0.021 | -0.038 ± 0.059 | -0.065 to -0.026 |
| FHL | 0.307 / 0.252 | 0.324 / 0.268 | 0.234 / 0.185 | -0.090 ± 0.008 | -0.113 to -0.067 |
| Baker | 0.606 / 0.521 | 0.647 / 0.578 | 0.671 / 0.582 | +0.023 ± 0.106 | -0.020 to 0.060 |
| **Mean** | | | | **-0.021** (± 0.054 over folds) | -0.038 to -0.008 |

The range resamples blocks of 50 test frames with the seeds held fixed; resampling
folds and seeds as well gives -0.072 to 0.024. A second scorer, written from scratch,
gives the same scores for all 36 runs.

| Thermal fold, B to C | Recall at 0.1 false alarms per image | At 1 | Under 32 px, at 1 |
|---|---|---|---|
| MtErie | 21.6% to 17.8% | 51.4% to 52.9% | 46.5% to 47.9% |
| Carnation | 1.8% to 0.7% | 11.1% to 7.6% | 11.2% to 7.6% |
| FHL | 22.8% to 10.5% | 37.4% to 30.9% | 31.6% to 23.9% |
| Baker | 34.0% to 29.2% | 65.2% to 67.9% | 58.0% to 66.5% |

**Why, most likely (looked at after the result, so a lead and not a finding):** the
self-made boxes are right but narrow, and make the detector sure of wrong things. At
FHL 93% of them come from one Baker clip and none from Carnation; their median side is
55 px, where FHL's people are 17.5 px. C still finds as many people if every score
counts (46% against 42%), but its false alarms scoring 0.9 or more rise from 0.03 to
0.21 per image, and rise at MtErie and Baker too.

**What it does not show:**

- **That self-training cannot work on heat.** One round, one recipe, one 1% sample.
- **A cause.** Nothing was retrained to test the explanation.
- **Much about Carnation and Baker as places.** Each tests on one clip.

**Reproduce:** `tools/modal_job.py` with `--plans milestone-05-trial --camera thermal`,
one call per fold, then `tools/self_training_verdict.py thermal <fold>`. Its verdict line
is the trial's rule; the claim is read from `gain_ap_iou25`.

## Owner

Written by the owner at the end: what happened, why, what next.
