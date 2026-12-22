# 05 Learn without labels

**Live**, 2026-12-22 to 2027-01-05. Tasks: [#372](https://github.com/eoin-james-portfolio/aerial-search-lab/issues/372).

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
| **Cost** | Free GPU hours only. |
| **Needed from the owner** | One line on what to expect, before step 4. At the end, three lines on what was learned. |

| Step | Output | Status |
|---|---|---|
| 1. Is there room? | Score with a tenth of the labels against all of them | in progress |
| 2. Are the self-made boxes good? | Share that are right, and share of people they miss | waiting |
| 3. Small trial with each camera | Go or stop | waiting |
| 4. Full comparison | The gain at each site | waiting |

---

The rest is the technical detail.

## Claim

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

## Kill

- **No room:** if D beats B by under 0.05 on the mean of the folds, that camera
  stops at step 1.
- **Trial:** if C gains under 0.02 over B on the trial fold (RGB Carnation,
  thermal FHL, 3 seeds), that camera stops.
- **Harm:** if recall of people under 32 px falls in the trial, one change is
  allowed (the threshold or the ignored regions), then stop.

## End date

2027-01-05.

## Deliverable

The comparison table with ranges, pictures of right and wrong self-made labels,
a one-command reproduce, and an explainer (`docs/stepping-stones.md`).

## Known limits before starting

- The 10% of labels are blocks of 10 consecutive frames, taken across the
  training clips. Most unlabelled frames are therefore from flights that are
  partly labelled, which is easier than footage from a new place.
- The published gains are on COCO photographs with long training. No result was
  found for thermal drone footage or for WiSARD.

## Log

Newest first.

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

None yet.

## Owner

Written by the owner at the end: what happened, why, what next.
