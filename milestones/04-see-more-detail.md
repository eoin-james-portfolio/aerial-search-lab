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
| 1. Real footage on the free GPU (#327) | One short run on real frames, and the time a full run takes | after the upload |
| 2. Repeatable GPU runs (#341) | The same run gives the same answer twice | in progress |
| 3. Small trial | Go or stop | after 03 |
| 4. Full comparison | The score with and without the extra detail | after step 3 |

---

The rest is the technical detail.

## Claim

At 10% of labels, tiles at native resolution lift RGB `ap_iou25` by at least
0.10 over the untiled detector in at least 3 of the 4 folds, on the mean of 3
seeds.

- **Thermal is a separate question.** Its frames are barely shrunk today
  (640x512 to 560x448), so tiles alone should add little; enlarged tiles are
  tested as well. The thermal number is set from milestone 03's findings before
  any thermal run of this milestone.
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
- The full comparison cannot fit two weeks of free GPU hours: cut the thermal
  part first, then report what exists.

## End date

Two weeks after the start.

## Deliverable

The comparison table with ranges, before-and-after pictures from
`aerial-search viz`, a one-command reproduce, and a draft write-up.

## Log

Newest first.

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
