# 04 See more detail

**Full comparison finished** (2026-12-22): yes for RGB; for thermal, yes by a very small margin. It closes after milestone 03. Tasks: [#326](https://github.com/eoin-james-portfolio/aerial-search-lab/issues/326).

## In plain words

| | |
|---|---|
| **The question** | Does letting the tool see more detail find more people? |
| **Why it matters** | Today each picture is shrunk before the tool looks at it, and a distant person can shrink to a few dots. |
| **Best guess** | More detail finds more people, and helps most where they are tiny, like Carnation. |
| **How** | Cut each picture into overlapping pieces at full size, look at each piece, and join the answers. For the heat camera, whose pictures are small already, also enlarge the pieces. |
| **What it will show** | Before-and-after pictures, and a stronger score for later milestones to beat. |
| **Success** | A clear yes or no, on all four test sites, repeated three times. |
| **Stops if** | A small trial shows almost no gain. |
| **Needed from the owner** | At the end: read the result and write three lines on what was learned. |

| Step | Output | Status |
|---|---|---|
| 1. Real footage on the free GPU (#327, #351) | One short run on real frames, and the time a full run takes | done |
| 2. Repeatable GPU runs (#341) | The same run gives the same answer twice | done |
| 3. Small trial | Go or stop | **go** for both cameras |
| 4. Full comparison | The score with and without the extra detail | **done: yes**, thermal only just |

---

The rest is the technical detail.

## Claim

At 10% of labels, tiles at native resolution lift RGB `ap_iou25` by at least
0.10 over the untiled detector in at least 3 of the 4 folds, on the mean of 3
seeds.

- **Thermal is a separate question.** Its frames are barely shrunk today
  (640x512 to 560x448), so tiles alone should add little; enlarged tiles are
  tested as well. **Thermal claim:** tiles enlarged 2 times lift thermal
  `ap_iou25` by at least 0.05 over the untiled detector, in at least 3 of the 4
  folds, on the mean of 3 seeds. The reason is milestone 03's finding that FHL
  people of 8 to 16 px are found 0.055 of the time and those of 16 to 32 px 0.382.
- **Already known:** one full-resolution RGB run (MtErie, 100% of labels, one
  seed) scored 0.779 / 0.448 against 0.213 / 0.065 at the small size
  (`docs/supervised-baseline-results.md`). A gain is therefore likely there; what
  is unknown is whether it holds at 10% of labels, on every fold and over seeds.

## Baseline

Milestone 02's detector at 10% of labels: RGB 0.163 ± 0.042 / 0.046 ± 0.011,
thermal 0.256 ± 0.220 / 0.137 ± 0.146 (`ap_iou25` / `ap_iou50`, one seed, CPU).
It is run again on the GPU with the same seeds as the tiled runs. GPU scores are
compared only with GPU scores.

## Measured how

- Same detector, recipe, folds and test frames; only the input changes.
- Seeds 7, 8 and 9. Per fold, then mean and range, `ap_iou50` beside every
  `ap_iou25`, and recall by person size.
- The pilot uses two folds and a fixed sample of test frames. It is an
  evaluation change, so it is reviewed before it is used, and its scores are
  never quoted as results.
- Free Kaggle GPU hours only (30 a week). A quoted run needs a clean commit on
  `main` and verified data, as on the laptop.

## Kill

- The pilot gains under 0.04 `ap_iou25` on the 1080p fold: stop and write it up.
- The thermal pilot (FHL, 10% of labels, 3 seeds) gains under 0.03: drop the
  thermal part.
- The full comparison cannot fit two weeks of free GPU hours: cut the thermal
  part first, then report what exists.

## End date

Two weeks after the start.

## Deliverable

The comparison table with ranges, before-and-after pictures from
`aerial-search viz`, a one-command reproduce, and a draft write-up.

## Log

Newest first.

- 2026-12-22 · The Kaggle job is kept in `tools/` with a recipe (#327). Repeating
  the four Carnation runs with seed 7 gave the same predictions and scores, byte
  for byte. Next and waiting: unchanged.
- 2026-12-22 · Recall at 0.1 false alarms per image, read from the same 48 runs:
  RGB 0.073 to 0.238, thermal 0.104 to 0.133, mean over folds. The gain is far
  smaller for thermal there (`docs/good-enough.md`). Milestone 05 drafted, not
  started. Next and waiting: unchanged.
- 2026-12-22 · A reader with no background read each explainer; unclear wording
  was fixed, mainly that the target and the bars use different measures. The
  read is now a step in `docs/stepping-stones.md`. Next and waiting: unchanged.
- 2026-12-22 · The explainer now opens with the problem and the milestone in
  brief, as `docs/stepping-stones.md` sets out (#368). Next: close this after
  milestone 03. Waiting on the owner: the three lines here and in 03.
- 2026-12-22 · Before-and-after pictures and a draft explainer are done, on a
  private page linked from #326 (footage pictures stay out of this public
  repository until publishing is approved). Drawing them showed that some people
  are labelled twice, at most 2.5% of the labels of any fold (#365); both arms
  are scored on the same labels. Next: close this after milestone 03. Waiting on
  the owner: the three lines here and in milestone 03.
- 2026-12-22 · **Full comparison finished** (#363): 48 normal runs at `f36497d` on
  Kaggle T4s, 5.7 free session hours by Kaggle's quota. Both claims hold, thermal
  only just. A reviewer who did not produce the runs recomputed all 48 from the
  saved predictions and found no difference; wording was corrected. Next: before-and-after pictures and the write-up.

- 2026-12-22 · GPU memory fixed (#351). On a Kaggle T4 at batch 8, four scratch
  runs on real frames finished; thermal FHL at 100% of labels, run twice with
  seed 7, gave identical weights and predictions. Peak memory was 14.1 GB of
  14.6 GB, so a run with more boxes could still fail. Stop and resume was not
  tested on real frames. Next: the full comparison, in jobs of under an hour.
- 2026-12-22 · **Thermal pilot: go** (#358). FHL, 10% of labels, 200 test
  frames, seeds 7 to 9, runs at `fe6d3c7`. Against the untiled detector, tiles
  enlarged 2 times gain 0.19 mean `ap_iou25` (0.17 to 0.21), plain tiles 0.06
  (0.05 to 0.06); the stop line was 0.03. The gain is largest at 8 to 16 px, the
  sizes milestone 03 found were missed. Enlarging adds no new detail, so the
  likely reason is that people reach a size the detector handles better; that is
  not tested. Pilot runs are never quoted as results. Next: the full comparison
  on both cameras, with thermal tiles enlarged 2 times. Blocked by the GPU
  memory fix (#351); Kaggle answers again.
- 2026-12-22 · **Thermal numbers fixed before any thermal run** (drafted by
  Claude from milestone 03): pass at 0.05, stop at 0.03. Lower than for RGB,
  because thermal frames are barely shrunk today and enlarging adds no new
  detail. Pilot: FHL held out, plain, tiled and tiled at 2 times, seeds 7 to 9,
  200 test frames, 50 validation frames, on the laptop.
- 2026-12-22 · **RGB pilot: go** (#354). Carnation, 10% of labels, 200 test
  frames, seeds 7 to 9: tiles gain 0.31 `ap_iou25` on average, the same on every
  seed to within 0.02, against a stop line of 0.04. Pilot runs are never quoted
  as results. The two arms saw the same frames and labels for the same 300
  steps, but tiles cost about 20 passes per 1080p frame. People in deep shade
  are still missed. Next: the full comparison, which needs the GPU (#351 and the
  Kaggle sign-in).

- 2026-12-22 · Started. Milestone 03's evidence is merged and was recomputed by a
  reviewer who did not produce it. **Pilot fixed before any run:** RGB, 10% of
  labels, Carnation held out (the 1080p fold), plain against tiled, seeds 7, 8
  and 9, 200 test frames spread evenly (`--limit-test-frames 200`), 50
  validation frames. Stop if tiles gain under 0.04 mean `ap_iou25`. It runs on
  the laptop, both arms alike, because the thermal GPU runs ran out of memory
  (#351) and the Kaggle sign-in expired. Carnation because its people are the
  smallest; MtErie's gain at 4K is already known.
- 2026-12-22 · **Expectation** (wording drafted by Claude, used on the owner's
  instruction to proceed): more detail finds more people, and helps most where
  they are tiny, like Carnation.
- 2026-12-22 · Framing approved by the owner, to start after milestone 03's
  evidence is finished and checked by a fresh reviewer.

## Result

**Both claims hold, thermal only just.** RGB passes in 4 of 4 folds. Thermal
passes in 3 of 4, the minimum, and one of those (Carnation) by 0.001, with one
seed of three below the line. 10% of labels, full test sets, mean of seeds 7, 8 and 9 with the range in brackets,
commit `f36497d`.

| Camera, fold | Untiled `ap_iou25` / `ap_iou50` | Tiled `ap_iou25` / `ap_iou50` | Gain in `ap_iou25` | Pass |
|---|---|---|---|---|
| RGB, MtErie | 0.169 / 0.037 | 0.624 / 0.293 | 0.455 (0.415 to 0.494) | yes |
| RGB, Carnation | 0.194 / 0.057 | 0.520 / 0.337 | 0.325 (0.311 to 0.349) | yes |
| RGB, FHL | 0.101 / 0.036 | 0.293 / 0.178 | 0.191 (0.188 to 0.198) | yes |
| RGB, Baker | 0.189 / 0.049 | 0.593 / 0.509 | 0.404 (0.318 to 0.469) | yes |
| **RGB, mean ± sd over folds** | 0.163 ± 0.043 / 0.045 ± 0.010 | **0.507 ± 0.149 / 0.329 ± 0.137** | | line: 0.10 |
| Thermal, MtErie | 0.347 / 0.157 | 0.649 / 0.385 | 0.302 (0.265 to 0.327) | yes |
| Thermal, Carnation | 0.010 / 0.000 | 0.062 / 0.018 | 0.051 (0.048 to 0.055) | just |
| Thermal, FHL | 0.178 / 0.081 | 0.331 / 0.244 | 0.153 (0.099 to 0.208) | yes |
| Thermal, Baker | 0.512 / 0.272 | 0.503 / 0.404 | -0.009 (-0.083 to 0.084) | no |
| **Thermal, mean ± sd over folds** | 0.262 ± 0.216 / 0.128 ± 0.116 | **0.386 ± 0.252 / 0.263 ± 0.178** | | line: 0.05 |

Thermal tiles are enlarged 2 times; RGB tiles are at native resolution. Recall
at one false alarm per image, averaged over folds, goes from 0.194 to 0.503 for
RGB and from 0.278 to 0.405 for thermal.

Recall at one false alarm per image by person size, untiled to tiled, mean of 3
seeds, with the number of people in brackets:

| Camera, fold | under 8 px | 8 to 16 px | 16 to 32 px | 32 px and over |
|---|---|---|---|---|
| RGB, MtErie | none | none | none | 0.200 to 0.602 (1,770) |
| RGB, Carnation | 0.000 to 0.000 (2) | 0.000 to 0.003 (886) | 0.025 to 0.260 (2,902) | 0.417 to 0.763 (3,399) |
| RGB, FHL | 0.000 to 0.000 (2) | 0.000 to 0.003 (229) | 0.009 to 0.035 (2,744) | 0.266 to 0.593 (4,491) |
| RGB, Baker | none | none | 0.025 to 0.111 (27) | 0.206 to 0.582 (5,985) |
| Thermal, MtErie | none | 0.138 to 0.537 (419) | 0.308 to 0.714 (915) | 0.591 to 0.823 (490) |
| Thermal, Carnation | 0.000 to 0.000 (612) | 0.024 to 0.036 (1,003) | 0.116 to 0.310 (98) | 0.000 to 1.000 (1) |
| Thermal, FHL | 0.000 to 0.000 (225) | 0.046 to 0.165 (3,120) | 0.317 to 0.489 (3,763) | 0.652 to 0.824 (971) |
| Thermal, Baker | none | 0.138 to 0.004 (94) | 0.724 to 0.748 (1,264) | 0.444 to 0.434 (3,903) |

What it does not show:

- **People under 16 px are still almost never found in RGB** (recall 0.003 at
  Carnation, where they are 888 of 7,189 people).
- **Thermal at Carnation passes by 0.001** and stays unusable: 4% of people
  found at one false alarm per image.
- **Thermal at Baker gains nothing at `ap_iou25`**, though boxes fit better
  (`ap_iou50` 0.272 to 0.404). The seeds disagree (-0.083 to 0.084), and
  the reason is not known.
- **Thermal at Baker loses people of 8 to 16 px** (0.138 to 0.004, 94 people).
- The pilots used test frames from Carnation (RGB) and FHL (thermal). The pass
  lines and the zoom were fixed before each camera's first run.
- **Cost:** the tiled detector takes 20 passes per 1080p frame, 72 per 4K frame
  and 12 per thermal frame. Equal training steps, not equal compute.
- Plain thermal tiles were compared only in the pilot, so how much of the
  thermal gain comes from enlarging is known for FHL only.

Reproduce one run (a GPU, clean `main`); for the untiled arm, use
`--input cache` and leave out `--tile-zoom`:

```
uv run aerial-search train-baseline rgb --fold 210529_Carnation --percent 10 \
  --input tiled --device cuda --seed 7
uv run aerial-search train-baseline thermal --fold 210529_Carnation --percent 10 \
  --input tiled --tile-zoom 2 --device cuda --seed 7
```

## Owner

Written by the owner at the end: what happened, why, what next.
