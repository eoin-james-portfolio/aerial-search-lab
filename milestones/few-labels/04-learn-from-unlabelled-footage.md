# 4. Teach it from footage nobody labelled

**Being prepared since 2026-12-26; not live.** It starts after milestone 3. Approved 2026-12-25.
Issue [#443](https://github.com/eoin-james-portfolio/aerial-search-lab/issues/443). Part of
[Find people in drone footage with few labels](../../initiatives/few-labels/initiative.md).

DINOv2 first studies drone pictures without labels. It is then fine-tuned on the same few
labelled pictures as in milestone 3. The only difference between the two models is the study.

Choices marked *provisional* can change until the first study run starts, with the reason in
the Log, and not after it.

## Claim

With the same few labels, DINOv2 that studied first is a win over milestone 3's DINOv2 and over
the simple detector: at least 5 more people per 100 on average at 1 false alarm per picture,
better at 3 of the 4 check-up places, and ahead on average in each of the three repeats.

## Baseline

- Milestone 3's DINOv2, 12 runs for each camera. Not scored yet.
- The simple detector: colour 53.6, heat 66.6 people per 100 ([milestone 2](02-first-tool.md)).

## Measured how

- **The same as milestone 3:** labelled pictures, draws 7, 8 and 9, tiles, tuning pictures, every
  fine-tuning setting, the training length, and the scoring. `tools/compare_detectors.py` decides.
- **One study run for each camera** serves every test, because no check-up or hidden place is in it.
- **What it studies** (`tools/study_pictures.py`; the shares are *provisional*):

  | Camera | Source | Pictures | Share | Why this share |
  |---|---|---|---|---|
  | Colour | WiSARD, four study places | 5,802 | 40% | The same cameras and kind of search, but only 12 clips |
  | Colour | NOMAD | 500 | 25% | One from each of 500 clips: woods, fields, snow, beach |
  | Colour | SARD | 1,983 | 25% | People lying and sitting in grass and woods |
  | Colour | RGBTDronePerson | 6,125 | 10% | City streets, many at night: for variety only |
  | Heat | POP | 8,768 | 45% | People on the ground among trees, 19 flights |
  | Heat | RGBTDronePerson | 6,125 | 30% | City streets |
  | Heat | WiSARD, Hannegan | 1,137 | 25% | The same camera, but only 2 clips |

  Within a source, a clip counts by the square root of its length.
- **Method** (*provisional*): DINOv2's own way of learning, as the approved route says. The model
  sees two large and several small, partly hidden cuts of one picture, and learns to give them the
  same description as a slowly moving average of itself does. As in
  [ExPLoRA](https://arxiv.org/html/2406.10973v2), only the last block is trained in full; the
  others get small added layers (LoRA), which are merged into the weights afterwards.
- **Guard** (*provisional*): the relations between the parts of a picture are held close to those
  of the original DINOv2, as in [DINOv3](https://arxiv.org/abs/2508.10104). Long training can
  spoil the fine detail that a detector needs.
- **Quick check before any detector is trained:** a simple classifier, on frozen features of the
  few labelled training pictures, separates person from background. It is scored on the
  tuning pictures, before and after the study. It can only stop a study run that did
  harm; it does not choose between runs.
- **Small trial, for each camera:** the two places, three draws and tuning pictures of milestone
  3's trial, at milestone 3's length. The last model of the study run is used.

## Done when

Per camera: a win or no win against milestone 3's model and against the simple detector, or the
small trial's stop is recorded.

## Kill

Per camera: the small trial finds no more people than milestone 3's model, after one change. The
change (*provisional*) is the method: a masked copy learns to give the original DINOv2's
description of the whole picture. It is simpler, but it may only keep what the model knows.

## Deadline

None.

## Deliverable

Pictures of people it now finds that it missed before, and of any that it lost, with a table of all
three models.

## Steps

1. Fix the study pictures and their shares.
2. Write the study training, with tests, and have it reviewed by an agent that did not write it.
3. Time a short run on the GPU, and set the study run against the credit.
4. Study colour, run the quick check, then the small trial, then the full score. Repeat for heat.
5. Have the result checked, and write it up.

## Log

- 2026-12-26 · **Test written before any model has studied.**
  - **What published work says.** No detection result was found for a small DINOv2 that studied
    10,000 to 25,000 drone or heat pictures. ExPLoRA took a wheat detector from 52.1 to 54.5, with a
    larger model and far longer training. A [microscopy study](https://arxiv.org/html/2604.10609v1)
    gained almost nothing after fine-tuning. A gain of 5 is therefore uncertain, and "no
    win" is a likely result.
  - **DINOv2's training heads were never released,** so new ones start from nothing. They are
    trained first, with DINOv2 held still.
  - **No published guard was found to be tested with 32 pictures a step,** the most that has been
    timed on the free GPU. The quick check is there for this reason.
  - **Pictures:** NOMAD and 10 study clips were not on the GPU storage; they are being copied.
  - The small trial has milestone 3's weakness: its tuning pictures come from the places trained on.
  - Next: step 2. Blocked: steps 3 to 5, by the GPU credit and milestone 3.

## Result

Not started.

## Owner

Not answered yet.
