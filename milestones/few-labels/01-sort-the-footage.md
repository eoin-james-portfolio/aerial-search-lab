# 1. Sort the footage into learning and testing places, and check the labels

**Approved 2026-12-25.** Issue [#440](https://github.com/eoin-james-portfolio/aerial-search-lab/issues/440). Part of [Find people in drone footage with few labels](../../initiatives/few-labels/initiative.md).

A model tested on a hillside it trained on can score well by remembering the hillside.
This milestone makes sure it is only ever tested on places it has never seen, and that the
boxes it is marked against are right.

## Claim

Every place has one job, at most 10% of people are missed or wrongly boxed per camera, and
the scoring counts what a person would count.

## Baseline

None: this is groundwork. Earlier folds, label reviews and scoring code may be reused only
if they pass the checks below.

## Measured how

- **Places:** the table under Route in the initiative. A place covers every day filmed
  there, so the 2020 flights at Baker and Carnation belong to those check-up places and
  never to learning. `220109_Baker_Enterprise_IR_2` is part of Baker.
- **Few-label sets:** for each check-up place, 30 to 70 training pictures from the other
  three, spread over clips, and 100 tuning pictures from different flights than the training
  pictures. Where a place has one flight, a gap of at least 250 pictures separates them.
  Three draws, one per repeat, fixed before any training. The
  exact number is chosen and logged before the first draw; the sets for the final test
  follow the same limits.
- **Label check:** 200 random labelled pictures per camera, spread evenly over all places,
  looked at one by one. "Missed" is a clear person with no box. "Wrongly boxed" is a box
  with no person in it, or one that covers under a quarter of the person. Unclear cases are
  counted separately and left out. The result is given per place and per camera, with the
  number of people seen.
- **Scoring check:** 20 pictures with made-up marks, counted by hand first: people found,
  false alarms, doubles and near misses. A mark counts as right when it overlaps a person's
  box by a quarter or more (IoU 0.25); a half (IoU 0.5) is reported beside it.
- **Public datasets:** SARD, NOMAD, RGBTDronePerson and POP. For each: the licence read at
  its source, pictures per camera, and a look at 20 of them. Heat pictures are
  usable when they are taken from above and the licence allows training. If none are,
  milestone 4 is not run for heat, and that is reported.
- **Reviewer:** an agent that did not write the code reads the scoring and sorting code and
  tries to find a way for a test place to reach training.

## Done when

- One file lists every clip with its place and job. A test fails if a hidden place appears in
  any training, tuning or unlabelled list, if a check-up place appears in the unlabelled
  list, or if it appears in its own round's training or tuning.
- The few-label sets are fixed: three draws for each check-up place and camera, and three
  drawn from all four for the final test. Milestone 2 may draw smaller ones once.
- The label check is recorded with its counts, and the code's score equals the hand count on
  all 20 pictures.
- The public datasets are counted.
- Every fault the reviewer finds that could change a score is fixed and read again.

## Kill

Per camera: over 10% of people missed or wrongly boxed, and still over 10% in a fresh sample
of 200 after removing at most three clips. That camera then leaves the initiative.

## Deadline

None.

## Deliverable

A map of places by job, a sheet of pictures with their boxes, and the few-label sets.

## Steps

1. List every clip with its place, camera, picture count and job.
2. Extend the splitting code (`shared/aerial_search/src/aerial_search/data/folds.py`) from
   matched pairs to single-camera clips, and to the three jobs.
3. Draw the few-label sets.
4. Check the labels, the scoring and the public datasets.
5. Get the independent review, fix what it finds, and write up the result.

## Log

- 2026-12-25 · Drafted and approved with the plan. Nothing has run. Next: step 1, the list
  of clips. Blocked: nothing.
- 2026-12-25 · Before the first draw: each few-label set holds 60 training pictures (20 per
  training place; 15 per place for the final test) and 100 tuning pictures. Next: the
  draws. Blocked: nothing.
- 2026-12-25 · Steps 1 to 3 built, not yet independently reviewed: 80 clips listed with
  one job per place; rounds, draws and learning lists written by
  `aerial-search few-label-lists` and pinned in `few_labels.tsv`; the guard refuses each
  planted leak. The 609 empty label files of `220109_Baker_Enterprise_IR_2` are not
  trusted, because people are in view. Next: step 4, the label, scoring and dataset
  checks. Blocked: nothing.

## Result

Not started.

## Owner

Not answered yet.
