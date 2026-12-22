# 03 Show what we have

**Answered**, 2026-12-21 to 2027-01-08; waiting for the owner's closing lines. Tasks: [#322](https://github.com/eoin-james-portfolio/aerial-search-lab/issues/322).

## In plain words

| | |
|---|---|
| **The question** | With the heat camera, the tool finds some people at three test sites and almost nobody at the fourth, called Carnation. Why? |
| **Why it matters** | A rescue team needs to know when the tool will miss people. The failure also drags down every reported heat-camera average. |
| **Best guess** | Two things together: the people are tiny (far away), and they are faint, because sunlit ground is as warm as they are. |
| **What it will show** | Pictures of what the tool found and missed, a one-paragraph answer, and a short post showing the first result. |
| **Success** | The reason is known and backed by pictures and numbers. Showing that the guess was wrong also counts. |
| **Stops if** | Three working days on the question give no clear answer. The result is then "unexplained", and the next milestone starts. |
| **Needed from the owner** | Before the runs: one line on the expected result. At the end: read the draft post, decide whether to publish, and write three lines on what was learned. |

| Step | Output | Status |
|---|---|---|
| 1. Picture tool (#323) | Drone frames with boxes around real people and around the tool's guesses | done |
| 2. Find the reason (#324) | The answer, with evidence | done |
| 3. Showcase (#325) | A draft post and an up-to-date README | in progress |

---

The rest is the technical detail.

## Claim

With Carnation held out, thermal `ap_iou25` is 0.000 to 0.009 for every method
and share of labels; the other three folds reach 0.028 to 0.692. Two causes
together explain it:

1. **Size.** 94% of the fold's people (1,615 of 1,714) are under 16 px, and
   people that small score badly at every site.
2. **Low contrast.** The larger people fail too, because they barely stand out
   from warm ground. Test: at FHL, among people of 16 px or more, the faintest
   quarter is found less than half as often as the brightest quarter (recall
   at 1 false alarm per image).

What October already shows (fine-tuned detector, 100% of labels, seed 7,
`ap_iou25` / `ap_iou50` over all sizes, then `ap_iou25` by size):

| Fold | All | 8–16 px | 16–32 px |
|---|---|---|---|
| Carnation | 0.007 / 0.000 | 0.060 | 0.004 (98 people) |
| FHL | 0.220 / 0.114 | 0.048 | 0.352 |
| MtErie | 0.368 / 0.180 | 0.122 | 0.336 |
| Baker | 0.580 / 0.410 | 0.026 | 0.630 |

So size is not the whole story. RGB-thermal pairing is not a suspect: this
view uses thermal frames with thermal labels only.

## Baseline

The October fine-tuned detector (`docs/supervised-baseline-results.md`),
unchanged. It kept scores but no predictions, so it is run again. Seed 7 must
reproduce the October scores above before anything else is read from it.

## Measured how

- Thermal, Carnation then FHL held out, 100% of labels, seeds 7, 8 and 9: six
  runs of about 11 minutes each on the laptop, from a clean `main`.
- Contrast of a person: mean brightness inside the box minus the median of the
  ground around it, fixed in code before the predictions are read.
- 20 frames per site, drawn with a fixed seed: are the boxes on people, and
  what does the detector mistake for a person?
- Results as mean and range over the three seeds.

## Kill

- The contrast claim is wrong if the faintest quarter is found at least half
  as often as the brightest, on average over the three seeds.
- No cause after 3 working days: write "unexplained", show thermal means with
  and without Carnation, and end the milestone.
- If the drawn frames show bad labels, stop and fix those first, in their own
  issue.

## End date

2027-01-08.

## Deliverable

The picture tool (#323), the answer with its evidence (#324), and Showcase 0:
the October result with pictures, a draft post and a current README (#325).

## Log

Newest first. Each session adds a dated line: done, next, blocked. Only the
owner writes the expectation lines.

- 2026-12-22 · Decided by the owner: the post goes public with its pictures,
  once the owner has rewritten it. The draft now opens with the problem and the
  milestone in brief. Next: the rewrite, then the three lines below.
- 2026-12-22 · Six runs done on a clean `main`; both contrast checks pass.
  A fresh reviewer recomputed the main numbers, which agree, and asked for
  weaker wording, an uncertainty interval and the effect by size; all are in
  the Result. Next: #325, and the milestone 04 pilot. Blocked: no.
- 2026-12-22 · Two checks fixed before any prediction was read
  (`tools/contrast_controls.py`). First, the faint-to-bright gap is measured
  again inside each flight and size range. Second, Carnation's recall is
  compared with what it would be if its people were found as often as FHL
  people of the same size and contrast. If that expected recall is more than
  twice the actual one, size and contrast do not fully explain Carnation, and
  the answer says so. The size and contrast groups were chosen from the
  labels alone: they match 66% of Carnation's people to at least 10 FHL people,
  and inside them Carnation's people are on average 0.2 px smaller and 1 grey
  level fainter. The other 34% have no FHL match, so the check says nothing
  about them. Seed 7 reproduced October on both folds.
- 2026-12-22 · Contrast measure fixed in code before any prediction was read
  (`evaluation/contrast.py`). The kill line is read as mean recall of the
  faintest quarter over mean recall of the brightest, across the three seeds.
  Known limit: most of FHL's brightest people come from one flight and are
  slightly larger, so a gap is also checked within flights and sizes.
- 2026-12-22 · Approved by the owner: the six laptop runs; a private Kaggle copy
  of WiSARD; free Kaggle GPU jobs; milestone 04, once 03's evidence is finished
  **and** a fresh reviewer who did not produce it has checked it. Spending,
  deleting and publishing still wait for the owner.
- 2026-12-22 · **Expectation for #324** (wording drafted by Claude, agreed by
  the owner before any run): both causes matter. 94% of the people at Carnation
  are tiny, but the larger ones are missed too.
- 2026-12-22 · Status page added (`status/`): timeline, open decisions and
  changes. No progress on the question itself. Next: #323. Blocked: no.
- 2026-12-21 · Reframed from one cause to two, after reading the October
  scores by size and looking at six Carnation frames (boxes sat on people).
  An unofficial brightness check also pointed to faint people; #324 redoes it
  properly. Pages rewritten in plain words (#334). Next: #323. Blocked: no.
- 2026-12-21 · The owner approved the framing and made it live. The factory
  pilot here (#310, PR #311) is parked while a milestone is live.
- 2026-12-21 · Framing drafted in the reset (#321).

## Result

**Carnation's people are tiny and faint, and at FHL people like that are mostly
missed too.** 94% are under 16 px. Among FHL's larger people the faintest
quarter is found 0.38 times as often as the brightest, so the kill line (0.5) is
passed. Where Carnation's people can be matched to FHL people of the same size
and contrast (66% of them), the misses are about as expected. The other 34%,
all under 8 px, have no match and were not tested. This is an
association, not a proven cause. One part is not explained: Carnation's few larger people are found
about a third as often as FHL people of the same size and contrast.

Fine-tuned detector, thermal, 100% of labels, mean (range) over seeds 7 to 9.
Recall is at 1 false alarm per image, for a box overlap (IoU) of at least 0.25.

| Site, size | People | `ap_iou25` | `ap_iou50` | Recall |
|---|---|---|---|---|
| Carnation, all | 1,714 | 0.010 (0.007 to 0.014) | 0.000 (0.000 to 0.000) | 0.009 (0.003 to 0.016) |
| Carnation, under 8 px | 612 | 0.002 (0.000 to 0.004) | 0.000 (0.000 to 0.000) | 0.000 (0.000 to 0.000) |
| Carnation, 8 to 16 px | 1,003 | 0.073 (0.060 to 0.081) | 0.003 (0.001 to 0.006) | 0.011 (0.002 to 0.023) |
| Carnation, 16 to 32 px | 98 | 0.011 (0.004 to 0.024) | 0.000 (0.000 to 0.000) | 0.041 (0.031 to 0.051) |
| FHL, all | 8,079 | 0.225 (0.210 to 0.246) | 0.111 (0.099 to 0.121) | 0.288 (0.280 to 0.299) |
| FHL, under 8 px | 225 | 0.000 (0.000 to 0.000) | 0.000 (0.000 to 0.000) | 0.000 (0.000 to 0.000) |
| FHL, 8 to 16 px | 3,120 | 0.053 (0.048 to 0.058) | 0.008 (0.003 to 0.014) | 0.055 (0.045 to 0.063) |
| FHL, 16 to 32 px | 3,763 | 0.363 (0.352 to 0.372) | 0.141 (0.140 to 0.144) | 0.382 (0.370 to 0.395) |
| FHL, 32 px or more | 971 | 0.553 (0.487 to 0.600) | 0.428 (0.366 to 0.469) | 0.747 (0.730 to 0.757) |

Carnation has one person of 32 px or more, left out of the table.

| Contrast check, recall | Faintest quarter | Brightest quarter |
|---|---|---|
| FHL, 16 px or more | 0.239 (0.218 to 0.260) | 0.627 (0.611 to 0.649) |
| The same, inside each flight and size range | 0.241 (0.223 to 0.258) | 0.602 (0.573 to 0.628) |

| Carnation recall | Expected from FHL people of the same size and contrast | Actual |
|---|---|---|
| All matched people (66%) | 0.016 (0.014 to 0.019) | 0.013 (0.004 to 0.024) |
| Under 16 px | 0.007 (0.005 to 0.009) | 0.010 (0.002 to 0.022) |
| 16 px or more | 0.119 (0.111 to 0.126) | 0.040 (0.030 to 0.051) |

Median contrast, in grey levels: Carnation 9 under 16 px and 22 above; FHL 45
and 54.

**How sure:** the ranges above cover seeds only. Neighbouring video frames are
alike, so the 0.38 was also drawn again over 42 blocks of 100 frames: the 95%
interval is 0.23 to 0.60. It reaches past 0.5, so the effect is likely, not
certain. It is strong for smaller people and weak for large ones:

| FHL people | Count | Faintest over brightest quarter |
|---|---|---|
| 16 to 20 px | 1,876 | 0.12 |
| 20 to 24 px | 974 | 0.29 |
| 24 to 32 px | 913 | 0.56 |
| 32 px or more | 971 | 0.78 |

**The unexplained part.** The rule fixed beforehand compares all matched people,
and it passes: expected recall is not more than twice the actual. That test is
weak, because nearly all of them are tiny and tiny people are missed at both
sites. Split by size, the larger people fall short. Those 99 boxes come from 93
frames of one flight, at most two in a frame, so they are probably very few
people seen many times.
False alarms on one table may add to the shortfall by raising the score
a detection needs; that is not measured here.

The interval, the ratios by size and the 16 px split were added after the
results were seen.

**The drawn frames** (20 per site, seed 7, sample seed 324): the boxes are on
people. At Carnation every false alarm drawn (score 0.3 or more) is the same
table with chairs, confirmed in the colour frames. One shape under a tent may
be an unlabelled person; the colour camera does not show it.

**Limits:** one detector and two sites. Size is held within broad ranges, not
fixed. The two sites are scored by two different models, each trained without
its own test site. Carnation is a single flight.

**Reviewed** by a reviewer who did not produce it: size, contrast, matching and
recall recomputed with separate code, and the main numbers agree.

**Reproduce:** the six runs were made at commit `3b055d7`, for `<fold>` in
`210529_Carnation` and `210924_FHL` and `<seed>` in 7, 8 and 9:
`uv run aerial-search train-baseline thermal --fold <fold> --percent 100 --device cpu --seed <seed>`.
The analysis is newer, so run `tools/contrast_recall.py` and
`tools/contrast_controls.py` from the current `main`
(`docs/knowledge/recipes.md`). Scores by size are in each run's
`detection_metrics.json`.

## Owner

Written by the owner at the end: what happened, why, what next.
