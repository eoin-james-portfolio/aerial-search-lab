# 06 Cut false alarms

**Not run.** Stopped on 2026-12-25 before any result, when the
[few-labels plan](../initiatives/few-labels/initiative.md) replaced this one. It stays a
candidate fix for that plan's milestone 5. Issue:
[#423](https://github.com/eoin-james-portfolio/aerial-search-lab/issues/423).

## In plain words

| | |
|---|---|
| **The question** | Can a large pretrained model, given a second look at each box, tell people from things that only look like people? |
| **Why it matters** | At one false alarm per ten pictures, the tool finds a quarter of the people. It is as sure about a boulder or a dog as about a person, so a stricter cutoff does not help. |
| **How** | The detector proposes boxes as before. A larger model looks at each box up close and scores it again. |
| **What it will show** | People found at the same few false alarms, with and without the second look. |
| **Stops if** | A small trial gains almost nothing. |
| **Cost** | About 7 GPU hours, about $6, inside Modal's free monthly credit. |

| Step | Output | Status |
|---|---|---|
| 1. What are the false alarms? | Their kinds, per camera and site | **done** |
| 2. Merge overlapping boxes better | More people found, with no training | **done: yes** |
| 3. Small trial of the second look | Go or stop, per camera | next |
| 4. Full comparison | The gain at each site | planned |

---

The rest is the technical detail.

## Claim

At 10% of labels, scoring the merged detector's boxes again with SigLIP 2, adapted on
the labelled frames (LoRA), raises recall at 0.1 false alarms per image by at least
0.05 over the same merged boxes, on the mean of 3 seeds, with a gain in at least 3 of
the 4 folds, while recall at 1 false alarm per image falls by at most 0.02. RGB and
thermal are separate claims with the same line.

**Change from the draft in `project.md`:** it asked for a lead of one standard deviation
over folds. That measures how much the sites differ, not how much a score wobbles: for
this measure it is 0.12 (RGB) and 0.17 (thermal), against about 0.05 over seeds. It also
allowed eight chances to win (two cameras, two label levels, two false alarm levels).

## Baseline

Step 1 of milestone 05's arm B at 10% of labels (600 steps, seeds 7, 8, 9), with its
saved boxes merged at IoU 0.1. Recall at 0.1 false alarms per image, mean ± standard
deviation over seeds:

| Fold | RGB | Thermal |
|---|---|---|
| MtErie | 0.316 ± 0.013 | 0.408 ± 0.038 |
| Carnation | 0.227 ± 0.011 | 0.018 ± 0.010 |
| FHL | 0.167 ± 0.036 | 0.221 ± 0.006 |
| Baker | 0.445 ± 0.103 | 0.360 ± 0.100 |
| **Mean** | **0.289** | **0.252** |

## Measured how

- **Arms:** (0) merged boxes; (1) frozen SigLIP 2 with a linear layer; (2) SigLIP 2 with
  LoRA, the claim. Same boxes in all three; only their scores differ.
- **Trial folds:** MtErie and FHL, both cameras: the two sites with the most test
  flights, a rule that uses no score. Thermal has more to gain there than on average, so
  a pass is a go and not evidence for the claim.
- **Training:** crops at twice the box size from the labelled 10% of frames. Negatives
  are the detector's own wrong boxes and random background. LoRA settings are fixed
  before training. The step and the mix of old and new score are chosen on the 100
  validation frames, which count as labelled. The test is scored once.
- **Fixed settings** (`projects/second-look/src/second_look/recipe.py`):
  - **Model:** SigLIP 2 ViT-B/16 at 224 px. LoRA rank 8, alpha 16, on the query, key,
    value and output projections.
  - **Training:** AdamW, 1,000 steps of 64 crops, half of them people. Learning rate 1e-4
    for LoRA and 1e-3 for the linear layer, 50 warm-up steps, cosine decay, weight decay
    0.01.
  - **Crops:** four jittered crops per labelled person, and detector boxes with IoU of at
    least 0.5 with a person. Negatives have IoU under 0.1 with every person and at most a
    quarter of their area inside one; one random box per three wrong detector boxes, and
    never fewer random boxes than labelled people. Every other box is left out.
  - **Choice:** every 200 steps, with the crop score's share of the final score at 0, 0.25,
    0.5, 0.75 or 1. Recall at 0.1 false alarms per image decides, then `ap_iou25`, then
    the earlier step.
- **Small people:** recall under 32 px in the Kill section is read at 1 false alarm per
  image, as in milestone 05.
- **Never used:** what the wrong boxes on the test sites show. No prompt or negative
  class may name such an object.
- **Reported beside it:** `ap_iou25` and `ap_iou50`, recall at 1 false alarm per image,
  recall under 32 px, and both false alarm levels at every fold.

## Kill

Read per camera, on the mean of 2 folds and 3 seeds, against arm 0:

- **Go:** gain of at least 0.05; both folds gain; recall at 1 false alarm per image falls
  by at most 0.02; recall under 32 px does not fall; and the gain is still at least 0.02
  with each fold's three most repeated wrong tracks ignored in both arms.
- **Stop:** gain under 0.02.
- **Anything between is unclear:** no full comparison without the owner.

The baseline's spread over seeds gives the mean gain a standard error of about 0.016
(RGB) and 0.012 (thermal), so 0.05 is three to four of them and 0.02 under two.

## What could fool it

- **One object.** In thermal MtErie most confident wrong boxes are one dog. Rejecting it
  could pass the trial alone, hence the last guard.
- **Missing labels.** Some wrong boxes at RGB FHL and thermal Baker look like people the
  dataset does not label. A better model is penalised for them.
- **Size.** A gain shows that a second look helps, not that a large model does. A small
  model on the same crops is needed before saying so.

## Log

Newest first.

- 2026-12-25 · **Stopped: held for milestone 5 of the few-labels plan.** The code is on
  `main` (#429 to #447) and an independent review found no fault that would give a wrong
  verdict. One GPU job, thermal MtErie seed 7, was started and stopped before it wrote any
  output, at a cost of $0.07. **No trial score exists**, and the code has never finished a
  run on a GPU.
  What exists: `aerial-search second-look`, the `milestone-06-trial` plan of
  `tools/modal_job.py`, `tools/second_look_verdict.py`, and `tools/merge_rule.py`.
  Before reuse: the labelled pictures, places and pass lines are the old plan's, so the
  test must be rewritten for the new places and few-label sets. The trial was estimated at
  7 GPU hours and $6. The merge rule's figures below come from saved runs; repeat them from
  `main` before quoting them in the new plan.
  Next: nothing here. Blocked: nothing.
- 2026-12-25 · **The trial's settings and last guard, fixed before any run.** The guard now
  ignores three tracks per fold and not one. A track is one wrong object followed from
  frame to frame by overlap, with the three seeds pooled. In thermal MtErie the dog moves
  and breaks into several tracks: the longest covers 12 of the 79 frames with a confident
  false alarm, the longest three 28, all of the dog. Elsewhere the three cover 241 of 559
  (thermal FHL), 184 of 721 (RGB FHL) and 25 of 119 (RGB MtErie). The guard is still
  partial: the dog is in more frames than these.
  A detector box with more than a quarter of its area inside a person is no longer a
  negative, because its crop shows that person.
  Next: the trial. Blocked: nothing.
- 2026-12-25 · **Steps 1 and 2.** Prepared after the owner asked for work to continue
  past milestone 05.
  **The false alarms:** in the 24 arm B runs, at 0.1 false alarms per image, 59 to 99% of
  the wrong boxes are plain background at five of the eight camera and site pairs, scoring
  nearly as high as people. At MtErie (thermal) and Baker (both) most are second or partial
  boxes on a person. A reading of 30 boxes per pair found a few objects repeated frame
  after frame.
  **Merging:** boxes are merged when their IoU exceeds 0.1, in place of 0.5. The rule was
  the best of five on validation frames only (18 labeller runs, mean over the 8 pairs of
  recall at 0.1 false alarms per image: 0.185 to 0.218). An earlier look at the test
  scores had compared the same rules, so the choice is not fully blind.
  **On the test sites** (24 runs): recall at 0.1 rises from 0.251 to 0.289 in RGB and from
  0.194 to 0.252 in thermal; at 1, from 0.532 to 0.564 and from 0.476 to 0.497.
  `ap_iou25` rises by 0.009 and 0.004, `ap_iou50` falls by 0.014 and 0.019. Merging this
  hard can join two people standing close together. Milestone 05's heat result stays a no
  with it. A separate scorer gives the same numbers.
  The gain is uneven: RGB Baker (+0.112) and thermal MtErie (+0.180) give most of it,
  and some correct boxes are lost.
  **Repeat it:** `tools/merge_rule.py`, both commands in its first lines.
  Next: build the second look, then the trial. Blocked: nothing.

## Owner

Written by the owner at the end: what happened, why, what next.
