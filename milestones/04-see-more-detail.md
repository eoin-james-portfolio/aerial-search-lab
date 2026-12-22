# 04 See more detail

**Small trial under way** (2026-12-22). It goes live when milestone 03 closes. Tasks: [#326](https://github.com/eoin-james-portfolio/aerial-search-lab/issues/326).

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
| 4. Full comparison | The score with and without the extra detail | next |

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

Empty until the milestone ends.

## Owner

Written by the owner at the end: what happened, why, what next.
