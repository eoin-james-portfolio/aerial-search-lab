# 3. Swap in a large pretrained model

**Being prepared since 2026-12-26; not live.** Milestone 2 is still live and waits for GPU
credit. Approved 2026-12-25. Issue [#442](https://github.com/eoin-james-portfolio/aerial-search-lab/issues/442). Part of [Find people in drone footage with few labels](../../initiatives/few-labels/initiative.md).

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
  is still to be chosen. The GPU plan is `few-labels-dinov2-length` in `tools/kaggle_job.py`.

  | Setting | Value | Where it comes from |
  |---|---|---|
  | Optimiser | AdamW | [ViTDet](https://arxiv.org/html/2203.16527v2), [RF-DETR](https://github.com/roboflow/rf-detr) |
  | Learning rate, new layers | 0.0001 | Both use it |
  | Learning rate, DINOv2 | 0.00001 | ViTDet lowers the rate block by block, by 0.7 each; the geometric mean over its 12 blocks is a tenth of the new layers' |
  | Weight decay | 0.0001 | RF-DETR, and the simple detector. ViTDet uses 0.1 |
  | Pictures per step, warm-up, tiles | 8, 50 steps, unchanged | The simple detector's |

  - **Published practice does not agree on DINOv2's rate.** RF-DETR gives it a higher base rate
    than the new layers, 0.00015, and also lowers it by block. The lower rate is the cautious
    choice for about 60 pictures. It is the first thing to change if the trial fails, as the
    Kill line allows one change.
  - **Differs from ViTDet:** one rate for the whole of DINOv2, no random skipping of blocks, and
    a warm-up of 50 steps, not 250, because the shortest run is 300.
  - The DINOv2 paper, as far as it was read, gives no settings for training a detector.
  - `tools/dinov2_trial.py` picks the length and applies the Kill line, from the marks alone.
  - **What the trial must beat,** the simple detector on the same tuning pictures, draws 7, 8, 9:

    | Camera | Hardest place | Baker | Mean |
    |---|---|---|---|
    | Colour | Carnation 83.5, 70.3, 81.6 | 76.5, 71.6, 67.0 | 75.1 |
    | Heat | FHL 76.9, 78.3, 81.1 | 78.4, 73.9, 74.5 | 77.2 |

  - **The trial cannot show how DINOv2 does at a new place.** The tuning pictures come from the
    places trained on. The simple detector finds 78.5 of 100 people on them for Carnation, and
    40.8 at Carnation itself. A gain that only shows at new places could be stopped here by
    mistake. The rule stays as written, and a stop is reported with this beside it.
  - Next: one timing run on the GPU. Blocked: by the credit.

## Result

Not started.

## Owner

Not answered yet.
