# 03 Show what we have

**Live**, 2026-12-21 to 2027-01-08. Tasks: [#322](https://github.com/eoin-james-portfolio/aerial-search-lab/issues/322).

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
| 2. Find the reason (#324) | The answer, with evidence | in progress |
| 3. Showcase (#325) | A draft post and an up-to-date README | after step 2 |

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

Empty until the milestone ends.

## Owner

Written by the owner at the end: what happened, why, what next.
