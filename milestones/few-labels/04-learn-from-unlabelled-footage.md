# 4. Teach it from footage nobody labelled

**Being prepared since 2026-12-26; not live.** It starts after milestone 3. Approved 2026-12-25.
Issue [#443](https://github.com/eoin-james-portfolio/aerial-search-lab/issues/443). Part of
[Find people in drone footage with few labels](../../initiatives/few-labels/initiative.md).

DINOv2 first studies drone pictures without labels. It is then fine-tuned on the same few
labelled pictures as in milestone 3. The only difference between the two models is the study.

Choices marked *provisional* can change until the first study run that counts. All are fixed
before it, on a commit on `main`. The timing run before that keeps no model and reads no label.

## Claim

With the same few labels, DINOv2 that studied first is a win over milestone 3's DINOv2 and over
the simple detector: at least 5 more people per 100 on average at 1 false alarm per picture,
better at 3 of the 4 check-up places, and ahead on average in each of the three repeats.

## Baseline

- Milestone 3's DINOv2, 12 runs for each camera. Not scored yet.
- **If milestone 3 stopped at its small trial,** there is no chosen length and no full score. The
  length is then the best of its three on the trial's average (the shorter on a tie), with
  the settings of its last attempt. If the studied model passes its own trial, the 12 full
  runs without the study are made too, and both are scored together.
- The simple detector: colour 53.6, heat 66.6 people per 100 ([milestone 2](02-first-tool.md)).

## Measured how

- **The same as milestone 3:** labelled pictures, draws 7, 8 and 9, tiles, tuning pictures, every
  fine-tuning setting, the training length, and the scoring. `tools/compare_detectors.py` decides.
- **Three study runs for each camera,** because one could be lucky. Study 7 goes with draw 7, 8
  with 8 and 9 with 9. No check-up or hidden place is in the study pictures, so the three
  serve every test.
- **What it studies** (`tools/study_pictures.py`; the shares are *provisional*):

  | Camera | Source | Pictures | Share | Why this share |
  |---|---|---|---|---|
  | Colour | WiSARD, four study places | 5,802 | 40% | The same cameras and kind of search, but only 12 clips |
  | Colour | NOMAD | 500 | 25% | One from each of 500 clips: woods, fields, snow, beach |
  | Colour | SARD | 1,983 | 25% | People lying and sitting in grass and woods |
  | Colour | RGBTDronePerson | 6,125 | 10% | City streets, many at night: for variety only |
  | Heat | POP | 8,768 | 55% | People on the ground among trees, 19 flights |
  | Heat | RGBTDronePerson | 6,125 | 30% | City streets |
  | Heat | WiSARD, Hannegan | 1,137 | 15% | The same camera, but only 2 clips, 4 minutes in all |

  Within a source, a clip counts by the square root of its length.
- **Method** (*provisional*): DINOv2's own way of learning, as the approved route says. The model
  sees two large cuts of a picture, one of them partly hidden, and eight small ones. It learns to
  describe them as a slowly moving average of itself describes the large ones. As in
  [ExPLoRA](https://arxiv.org/html/2406.10973v2), only the last block is trained in full; the
  others get small added layers (LoRA), which are merged into the weights afterwards.
- **Guard** (*provisional*): the relations between the parts of a picture are held close to those
  of the original DINOv2, as in [DINOv3](https://arxiv.org/abs/2508.10104). Long training can
  spoil the fine detail that a detector needs.
- **Settings** (*provisional*):

  | Setting | Value | Where it comes from |
  |---|---|---|
  | Length | 2,000 steps of 32 pictures | The credit. Published runs are far longer |
  | New head alone, DINOv2 still | First 200 steps | Chosen here |
  | Learning rate | 0.0001 for DINOv2, 0.0005 for the head; a tenth of the run to warm up, then down to 0 | 0.0001 in [DIET-CP](https://arxiv.org/html/2509.06990), also with 32 pictures; the head's is chosen here |
  | Added layers | Rank 8, on queries and values | ExPLoRA; the rank is chosen here |
  | Possible answers of the head | 8,192 | [DINOCell](https://arxiv.org/html/2604.10609v1) |
  | Moving average | 0.994, rising to 1; the average is the model kept | ExPLoRA |
  | Guard on the original's similarities | Weight 2, on the cuts that hide nothing | [MedDINOv3](https://arxiv.org/html/2509.02379v2); the cuts are chosen here |
  | What hidden parts are filled with | One learned vector that starts as the average part | Chosen here: the released vector is all zeros |
  | Cuts | 2 of 224 and 8 of 98 pixels, from one region. Colour: 320 pixels a side, 640 for NOMAD. Heat: 160, 320 for POP | DINOv2; the region gives a person about the size the detector sees |
  | Changes to a cut | DINOv2's flips, colours and blur; never inverted, and heat's brightness changed half as much | Either could hide a warm person |

- **Small trial, for each camera:** the two places, three draws and tuning pictures of milestone
  3's trial, at milestone 3's length only, against milestone 3's models of that length. With no
  real effect it would pass about half the time, so passing is not evidence of a gain.
- **The labels and tuning pictures play no part in the study.** It has no stopping rule of its
  own: the model after the last step is used.
- **Every setting of the detector must be equal, and the starting weights must differ.** The
  run records the SHA-256 of the weights it started from, and the comparison checks both.

## Done when

Per camera: a win or no win against milestone 3's model and against the simple detector, or the
small trial's stop is recorded. A stop is reported as "no gain at known places", not as "no win".

## Kill

Per camera: the small trial finds no more people than milestone 3's model, after one change. The
change (*provisional*) is the method: a masked copy learns to give the original DINOv2's
description of the whole picture. It is simpler, but it may only keep what the model knows. Its
settings are written here before its first run. Each camera starts with the first method.

A camera that milestone 2 drops is not run. The proposed test at a left-out training place, for
milestone 3's stop, applies here too if it is agreed.

## Deadline

None.

## Deliverable

Pictures of people it now finds that it missed before, and of any that it lost, with a table of all
three models.

## Steps

1. Fix the study pictures and their shares.
2. Write the study training, the comparison and the trial's rule, with tests, and have them
   reviewed by an agent that did not write them.
3. Time a short run on the GPU, set the study runs against the credit, and fix the settings.
4. Study colour, then the small trial, then the full score. Repeat for heat.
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
    - **Pictures:** NOMAD and 10 study clips were not on the GPU storage; they are being copied.
  - The small trial has milestone 3's weakness: its tuning pictures come from the places trained on.
  - **Changed after an independent review, before any run:** three study runs and not one; heat's
    WiSARD share from 25% to 15%; file sizes pinned as well as names; the settings and
    the case of a stopped milestone 3 written down. A planned check of person against background
    on the tuning pictures was dropped: it had no fixed limit and could have been repeated until it
    passed.
  - **The review found no check-up or hidden place in the study pictures,** by list, by file or
    among about 3,700 sampled frames compared as thumbnails.
  - **The training code was reviewed before any GPU run,** by an agent that did not write it. It
    found three faults that raise no error:
    - Hidden parts were filled with zeros, as DINOv2 was released. That spoiled the whole cut: its
      similarity to the unhidden one was 0.09 in colour and 0.10 in heat. With the average part it
      is 0.86 and 0.82 (4 pictures each, at random).
    - People in POP appeared at about twice the size the detector sees, by 13 measured by eye.
    - A run whose steps were all skipped ended as a success with DINOv2 unchanged. It now stops.
  - Checked again, the fixes hold. That review also found that a study job which Modal restarts
    would have refused itself. It now begins again, and ends early enough to keep its log.
  - Another review found that the scripts that decide a win accepted studies of another length or
    from code not on `main`. They are now refused.
  - Next: step 2. Blocked: steps 3 to 5, by the GPU credit and milestone 3.

## Result

Not started.

## Owner

Not answered yet.
