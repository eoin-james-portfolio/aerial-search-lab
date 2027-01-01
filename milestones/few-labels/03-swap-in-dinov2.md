# 3. Swap in a large pretrained model

**Live since 2026-12-29.** Approved 2026-12-25. Issue [#442](https://github.com/eoin-james-portfolio/aerial-search-lab/issues/442). Part of [Find people in drone footage with few labels](../../initiatives/few-labels/initiative.md).

DINOv2, a large model that learned from millions of ordinary photos without labels, replaces
the small detector's backbone. It is fine-tuned on the same few labelled pictures.

Choices marked *provisional* were made while preparing. They can change until the first trial
starts, with the reason in the Log, and not after it.

## Claim

With the same few labels, DINOv2 is a win over the simple detector: at least 5 more people per
100 on average at 1 false alarm per picture, better at 3 of the 4 check-up places, and ahead
on average in each of the three repeats.

## Baseline

The simple detector's 24 few-label runs of [milestone 2](02-first-tool.md), people found per
100 at 1 false alarm per picture:

| Camera | Mean | Mt Erie | Carnation | FHL | Baker | Needed for a win, mean |
|---|---|---|---|---|---|---|
| Colour | 53.6 | 66.5 | 40.8 | 42.0 | 65.2 | 58.6 |
| Heat | 66.6 | 68.8 | 61.3 | 55.7 | 80.6 | 71.6 |

The runs are not repeated. Their code, lists and marks are checked again when they are loaded.

## Measured how

- **The same as milestone 2:** labelled pictures, draws 7, 8 and 9, tiles, tuning pictures,
  scoring, and the figures shown beside each score.
- **Model** (*provisional*): the smallest DINOv2 (22 million weights, Apache 2.0) as the backbone
  of the same kind of detector, Faster R-CNN. Several picture sizes are made from its one grid
  of patches, as in [ViTDet](https://arxiv.org/abs/2203.16527). Every weight is
  trained except its position table, which cannot be trained repeatably on a GPU.
- **Picture size:** the tiles cover the same ground as the simple detector's. Colour tiles are
  padded from 384 to 392 pixels high, because DINOv2 reads squares of 14 pixels. They are not
  enlarged.
- **Tuning tries:** the simple detector had three, its training lengths. DINOv2 gets the same
  three: 300, 1,000 and 3,000 steps. Its other settings are fixed from published practice
  before the first trial and written in the Log.
- **Small trial, for each camera** (*provisional*): the three lengths, at the camera's hardest
  place and Baker, all three draws. Milestone 2 chose its lengths from one draw and left the
  hardest places out, and one choice was wrong for FHL. The length is the shortest within 1
  person per 100 of the best, on the tuning pictures.
- **Trial against the simple detector:** the same tuning pictures, places and draws, from the
  marks milestone 2 saved. Both models had their best checkpoint picked on these pictures, so
  both figures flatter.
- **Full score:** four places, three repeats, at the chosen length. Each check-up place is
  scored once.
- **Order:** colour, then heat.

## Done when

Per camera: a win or no win against the simple detector, or the small trial's stop is recorded.
The model that comes out of it also runs in the tool, on the same clip as milestone 2.

## Kill

Per camera: the small trial finds no more people than the simple detector, after one change.
DINOv2 still goes on to milestone 4.

## Deadline

None.

## Deliverable

The same clip side by side, simple detector and DINOv2, and a table of both beside the target.

## Steps

1. Add DINOv2 as a second backbone, with tests, and have it reviewed by an agent that did not
   write it.
2. Find a faster way to mark a clip on the laptop. DINOv2 took about 18 seconds for a 4K colour
   picture, against 4.3 for the simple detector.
3. Measure one training run and one full test pass on the GPU, and set the trial and the full
   score against the credit.
4. Run the small trial for colour, then the full score. Repeat for heat.
5. Mark the clip, have the result checked, and write it up.

## Log

- 2026-12-26 · **Test written before any DINOv2 score exists.**
  - **Heat's place in the comparison is not settled.** Milestone 2 may still drop a camera.
    Colour goes first, so nothing here depends on it yet.
  - Next: step 1. Blocked: steps 3 to 5, by the GPU credit; model downloads and local trials,
    until the laptop is on mains power.
- 2026-12-26 · **Step 1: DINOv2 added as a backbone, reviewed, and corrected. No model trained.**
  - **Exact grid steps.** torchvision assumes powers of two. DINOv2's steps of 3.5 to 28 pixels
    would have been rounded, which misplaces boxes without an error.
  - **Found by the independent review and fixed:** no search box fitted people over about 100
    pixels (19% of colour boxes, 10% of heat), so a fifth, coarser grid was added; the default
    attention does not train repeatably on a GPU; the run's record named the wrong starting
    weights. Layer norms were added after the new grids, as ViTDet has them.
  - **A limit to state beside the result:** the simple detector starts from a detector already
    trained on COCO, people included. DINOv2's detection layers start from nothing. A loss
    could mean that, and not worse features.
  - **Cost is not known yet.** The timing of 0.46 seconds a step used half precision and the
    faster attention. Real training uses neither.
  - **Milestone 2's remaining runs** must start from commit
    `8553c6dbdece2834d56857099fccdaa1c33fcd48`: the detector's code differs after this change,
    and the results table refuses mixed code.
  - Next: the real weights on the laptop, then a comparison script for the two detectors.
    Blocked: that, until mains power; GPU runs, by the credit.
- 2026-12-26 · **The comparison script is written, before any DINOv2 score exists.**
  `tools/compare_detectors.py` applies the initiative's three conditions for a win and prints
  the same tables for both detectors.
  - It refuses missing runs, mixed settings within a detector, and detectors that saw other
    tiles, batches or tuning pictures, or were checked on them more often than planned.
  - An independent review found that rounding could count an exact tie as better. Fixed.
  - Not yet run on real runs: that waits for the laptop to be free.
- 2026-12-26 · **DINOv2's training settings are fixed, before its first trial.** Only the length
  is still to be chosen. The GPU plans are `few-labels-dinov2-300`, `-1000` and `-3000` in
  `tools/kaggle_job.py`.

  | Setting | Value | Where it comes from |
  |---|---|---|
  | Optimiser | AdamW | [ViTDet](https://arxiv.org/html/2203.16527v2), [RF-DETR](https://github.com/roboflow/rf-detr) |
  | Learning rate, new layers | 0.0001 | Both use it |
  | Learning rate, DINOv2 | 0.00001 | ViTDet lowers the rate block by block, by 0.7 each; the geometric mean over its 12 blocks is a tenth of the new layers' |
  | Weight decay | 0.0001 | RF-DETR, and the simple detector. ViTDet uses 0.1 |
  | Pictures per step, warm-up, tiles | 8, 50 steps, unchanged | The simple detector's |

  - **RF-DETR also trains DINOv2 more slowly than the new layers.** Its rates average about
    0.000017 over the blocks, close to the value chosen here. If the trial fails, the one change
    the Kill line allows is DINOv2's rate. That gives DINOv2 six tries against the simple
    detector's three, which is stated beside any result that used it.
  - **Differs from ViTDet:** one rate for the whole of DINOv2, no random skipping of blocks, 8
    pictures per step and not 64, a smooth decay and not steps, norms and biases decayed too, and
    a warm-up of 50 steps, not 250, because the shortest run is 300.
  - The DINOv2 paper, as far as it was read, gives no settings for training a detector.
  - **How the Kill line is read:** the trial fails only if none of the three lengths beats the
    simple detector. If the length rule picks one that does not and another does, the shortest
    that does is used. `tools/dinov2_trial.py` applies this from the saved marks, and
    refuses trials that saw other tiles, batches or tuning pictures.
  - **What the trial must beat,** the simple detector on the same tuning pictures, draws 7, 8, 9:

    | Camera | Hardest place | Baker | Mean |
    |---|---|---|---|
    | Colour | Carnation 83.5, 70.3, 81.6 | 76.5, 71.6, 67.0 | 75.1 |
    | Heat | FHL 76.9, 78.3, 81.1 | 78.4, 73.9, 74.5 | 77.2 |

  - **The trial cannot show how DINOv2 does at a new place.** The tuning pictures come from the
    places trained on. The simple detector finds 78.5 of 100 people on them for Carnation, and
    40.8 at Carnation itself. A gain that only shows at new places could be stopped here by
    mistake. A stop is reported as "no gain at known places", never as "no win".
  - **Proposed, for the owner to agree:** before a stop, train both detectors without one of the
    three training places at a time and score them there. Stop only if DINOv2 gains nothing there
    either. It uses no new label and no check-up picture. About 18 short runs, roughly $3, and
    only if the trial fails twice.
  - **An independent review** of the trial found that the script could stop although one length
    was ahead, called a first failure final, and did not compare the two detectors' settings.
    Fixed. Each length is now its own plan, so a time limit cannot lose finished lengths.
  - **Real-run check of the scripts:** milestone 2's table came out identical from its 48 runs, and
    the simple detector compared with itself gives "no win shown".
  - Trials start only from a commit on `main`; the script refuses others.
  - Next: one timing run on the GPU. Blocked: by the credit.
- 2026-12-26 · **Step 2, first part: a faster form of attention for marking.** It gives the same
  boxes. DINOv2 alone went from 1.44 to 0.86 seconds for two tiles on the processor, timed once
  while other work ran. Training and scoring keep the slower form, which is repeatable on a GPU.
  - **Tried and dropped: checking 300 candidate boxes in each tile, not 1,000.** It changed none
    of 304 marks on 136 tuning pictures, but it also saves almost nothing: the trained simple
    detector averages 10 to 43 candidates in a tile, and passed 300 in 3 of 3,324. In
    made-up crowds it lost people.
  - **A first count was misleading.** It put 88% of the simple detector's operations in rechecking
    candidates, but used an untrained model on noise. The independent review found this.
  - **For a trained DINOv2, to check:** it has no cut-off for weak candidates, where the simple
    detector drops those under 0.05. It may therefore recheck far more than it needs.
  - Next: time DINOv2 on the laptop's graphics chip, when no other work is using it.
- 2026-12-26 · **DINOv2 runs from start to finish with its real weights, and can learn.** On the
  laptop's processor; no result here says how good it is.
  - **All 223 published weights loaded.** Training, saving and marking ran through the normal
    command. After 60 steps, 50 of them warm-up, it found 0 of 13 people in 6 heat pictures.
  - **Learning two training tiles by heart,** at the planned learning rates: after 122 steps it
    marked all 4 people with a score of 0.99 or more, boxes overlapping the labels by 0.90 to
    0.99. Its strongest wrong mark scored 0.01. The code can therefore learn; whether it finds
    people in new pictures is what the trial measures.
  - Next: marking time on the laptop's graphics chip, when free, then one GPU timing run.
    Blocked: the GPU run, by the credit.
- 2026-12-27 · **Step 2 done: marking on the laptop's graphics chip gives the same marks, faster.**
  Seconds for one 4K colour picture of 72 tiles, with no other heavy work running:

  | Detector | Processor | Graphics chip |
  |---|---|---|
  | Simple | 3.5 | 0.9 |
  | DINOv2, small | 18.3 | 9.7, or 9.0 in half precision |

  - **Same marks:** the trained simple detector gave the same 307 marks on 48 tuning pictures, half
    of them heat. DINOv2, after a short test training, gave the same 20 strongest boxes on one.
  - The marking tool now uses the chip when there is one. Scoring runs do not change.
  - **DINOv2 stays slow for the tool.** A one-minute 4K clip, read at 5 pictures a second, would
    take about 50 minutes, against 5 with the simple detector. The goal for the tool is a
    one-minute clip within 15 minutes, installation included, so DINOv2 would miss it in 4K.
    Reading fewer pictures a second is the simplest way out. It is decided only if DINOv2 wins.
  - Next: one GPU timing run. Blocked: by the credit.

- 2026-12-29 · **The colour trial is ready for Kaggle, with three choices written before any
  DINOv2 score.** Kaggle's free hours were agreed for the whole initiative on the same day.
  - **Proposed: the trial only picks the length** and cannot stop colour, because its pictures
    come from places the model trained on and cannot show a gain at a new place. The full score
    at the four check-up places would decide. Until this is agreed, the Kill line stands as
    written. It replaces the proposal of 2026-12-26 for an extra check before a stop. The length
    is the shortest within 1 person per 100 of the best on the tuning pictures.
  - **The comparison is also reported as a difference with its range** over the four places, beside
    win or no win. Four places are few: milestone 2's gap of 4.96 had a rough 95% range of about
    0 to 10.
  - **Colour only for now.** Kaggle's copy of the footage lacks nine heat clips.
  - **Same code for every DINOv2 run:** commit `cfd0510a22c5f668729db4a8ff4db46936ddb16e`. A Kaggle job
    for one camera now uses both GPUs, one place on each.
  - Next: lengths 300 and 1,000, then 3,000. Blocked: nothing; the jobs start
    as Kaggle's two job slots free up.
- 2026-12-29 · **The first two jobs, 300 and 1,000 steps, ran out of GPU memory and trained
  nothing.** All 12 runs stopped at their start. A T4 has 14.6 GB, and memory for real training
  had not been measured on a GPU before the launch.
  - **Fix:** DINOv2's blocks are recomputed in the backward pass instead of stored. A test shows
    that the gradients are identical. Runs get slower. `tools/dinov2_timing.py` predates this, so
    its times and memory no longer describe training.
  - **Replaces the commit above:** all DINOv2 runs use the commit on `main` that holds this fix.
    It also has transformers 5.25.0 instead of 5.18.0. The simple detector does not use that
    library.
  - Next: the same three lengths again. Blocked: nothing.
- 2026-12-29 · **The next two jobs ran out of memory too, one step later. Training now fits.**
  All 12 runs stopped at the first step's backward pass: again
  the memory of a whole step had not been measured on a GPU before the launch.
  - **Cause:** torchvision's repeatable way of cutting out boxes asks for 3.1 GB at once
    (jobs `fl-dinov2b-rgb-300` and `-1000`, commit `5d5bbfa`).
  - **Fix:** the same result from two matrix products, one tile at a time. A test compares features
    and gradients with torchvision's.
  - **Measured on a T4** (`modal run tools/dinov2_memory.py`): 3.7 of 14.6 GB in colour and 3.6 in
    heat, 2.2 s a step, and a repeated run gives identical weights.
  - **Expected cost:** about 8 of Kaggle's free hours for the three lengths, scoring not included.
  - **Replaces the commit above:** all DINOv2 runs use the commit on `main` that holds this fix.
    The GPU check is run before a long job whenever the model or the training step changes.
  - Next: the three lengths. Blocked: nothing.
- 2026-12-30 · **DINOv2 trains. After 300 steps it finds 47.9 of 100 people on the tuning
  pictures, against the simple detector's 75.1.** All six runs are lower. This is the shortest of
  three lengths, so it decides nothing yet (job `fl-dinov2c-rgb-300`, commit `7a75eb6`).
  - **The estimate of 8 hours was wrong:** it left scoring out. A 300-step run took 63 minutes, of
    which training is about 11. A 4K picture took about 7 s to score.
  - **The trial stays on commit `7a75eb6`,** because its three lengths must run the same code. At
    3,000 steps, draws 7 and 8 run now. Draw 9 does not fit this week's free hours and runs when
    they renew on 2 January.
  - **Predicting is faster from the next commit on,** for the full score: DINOv2 runs in half
    precision, and boxes are cut out by torchvision's usual version. Training is unchanged. The
    check on two saved runs is in #566, and `tools/dinov2_memory.py` compares the precisions.
  - Next: the 1,000- and 3,000-step scores. Blocked: draw 9, by the free hours.
- 2026-12-30 · **After 1,000 steps DINOv2 finds 70.0 of 100 people on the tuning pictures, up from
  47.9. The simple detector finds 75.1.** Job `fl-dinov2c-rgb-1000`, commit `7a75eb6`.

  | Detector | Baker 7, 8, 9 | Carnation 7, 8, 9 | Mean |
  |---|---|---|---|
  | Simple | 76.5, 71.6, 67.0 | 83.5, 70.3, 81.6 | 75.1 |
  | DINOv2, 1,000 steps | 68.7, 65.3, 73.3 | 74.8, 64.2, 73.5 | 70.0 |

  - **The 3,000-step job was lost.** Three of its four runs had finished when it reached its time
    limit, and a job packed its results only at the end. The limit was too short: the slowest run
    took 16,134 seconds, and 9,000 had been allowed for it.
  - **Fix:** a job saves each run as it ends, and the limits follow the measured times (#567).
  - **No GPU hours are left until January.** All six 3,000-step runs start on Modal when its credit
    renews on 1 January, on the same commit. Kaggle's hours renew on 2 January and are kept for
    the full score, because the two together do not fit either service.
  - **Heat can run on Modal,** which holds all its clips, so none need to be added to Kaggle.
  - Next: the 3,000-step runs. Blocked: by the credit, until 1 January.
- 2027-01-01 · **The six 3,000-step runs have started on Modal,** commit `7a75eb6`: Carnation,
  draws 7 to 9, two at a time, then Baker. They are expected to use about $19 of January's $30.
  - Next: compare the three lengths with `tools/dinov2_trial.py`. Blocked: nothing.

## Result

Not started.

## Owner

Not answered yet.
