# 03 Show what we have

Status: **live** since 2026-12-21, approved by the owner. Milestone issue:
#322.

Why first: every thermal mean carries one fold that scores about 0, nothing in
the repo can draw a box on a frame, and the only result so far (milestone 02)
was never shown. Laptop only, so it does not wait on a GPU.

## Claim

Thermal with Carnation held out scores `ap_iou25` 0.000 to 0.009 for every
method and share of labels, while the other three thermal folds score 0.028 to
0.692. The claim: **one named, checkable cause explains it**, shown on 20
sampled Carnation thermal test frames with true and predicted boxes drawn, and
by scoring again by person size.

Candidate causes, from the October notes: a label or pairing fault, or the
people being too small (1,615 of the fold's 1,714 thermal test people are under
16 px; `docs/detection-head-results.md`).

## Baseline

Milestone 02's runs: the fine-tuned detector and the frozen head, four
site-day folds, one seed (`docs/supervised-baseline-results.md`,
`docs/detection-head-results.md`). Those runs kept only their scores, no
predictions or weights. So the first step re-runs the October baseline for
thermal Carnation and FHL at 10% of labels on a clean `main`, which now saves
predictions, and checks that it reproduces the October scores (0.002 / 0.000
and 0.186 / 0.078). That is also the domain's "reproduce a known baseline
first" checkpoint.

## Measured how

- 20 Carnation thermal test frames sampled with a fixed seed, plus 20 from a
  normal fold (FHL) as a control, drawn with `aerial-search viz` (#323).
- Score again by person size with `rescore`, on the re-run's predictions. If
  a size bucket that exists in both folds scores far apart, size alone does
  not explain it.
- A data fault (boxes off the people, wrong pairing, wrong frames) is shown by
  pictures and counts, then fixed in its own issue with an Opus review, since
  it touches labels or pairing.
- Seeds: the re-runs only reproduce October's seed 7; this milestone tests no
  new method, so the domain's three-seed rule applies from milestone 04.

## Kill

No cause found after 3 working days on the diagnosis: write "unexplained" in
Result, show thermal means with and without Carnation, and end the milestone.

## End date

2027-01-08 (live from 2026-12-21; the holidays fall inside it).

## Deliverable

- `aerial-search viz`, drawing true and predicted boxes (#323).
- The Carnation verdict with its evidence (#324).
- Showcase 0: milestone 02's result with its first pictures (detections on an
  RGB and a thermal frame, score against share of labels with ranges), a draft
  write-up for the owner to rewrite, and an up-to-date README (#325).

## Log

Newest first. Each session adds a dated line: done, next, blocked. Only the
owner writes the expectation lines.

- 2026-12-21 · The owner approved the framing and made it live. Next: #323
  (draw boxes), then #324. The factory pilot here (#310, PR #311) is parked,
  as the domain rules require while a milestone is live.
- 2026-12-21 · Framing drafted in the reset (#321). Tasks #323, #324, #325.
  Next: owner approval (#328 item 1). Blocked: nothing for the work itself.

## Result

Empty until the milestone ends.

## Owner

Written by the owner at the end: what happened, why, what next.
