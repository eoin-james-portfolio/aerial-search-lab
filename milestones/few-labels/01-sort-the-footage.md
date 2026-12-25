# 1. Sort the footage and check the labels

**Proposed.** Part of [Find people in drone footage with few labels](../../initiatives/few-labels/initiative.md).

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
  Three draws, one per repeat, fixed before any training.
- **Label check:** 200 random labelled pictures per camera, spread evenly over all places,
  looked at one by one. The count is people missed or wrongly boxed, over all people seen.
- **Scoring check:** 20 pictures with made-up marks, counted by hand first: people found,
  false alarms, doubles and near misses. A mark counts as right when it overlaps a person's
  box by a quarter or more (IoU 0.25); a half (IoU 0.5) is reported beside it.
- **Reviewer:** an agent that did not write the code reads the scoring and sorting code and
  tries to find a way for a test place to reach training.

## Done when

- One file lists every clip with its place and job, and a test fails if a check-up or hidden
  place appears where it should not.
- The label check and the scoring check are recorded with their counts.
- The reviewer finds no open fault.

## Kill

Per camera: over 10% of people missed or wrongly boxed, and still over 10% after removing
the worst clips. That camera then leaves the initiative.

## End date

None. Milestones run in order, without dates.

## Deliverable

A map of places by job, a sheet of pictures with their boxes, and the few-label sets.

## Steps

1. List every clip with its place, camera, picture count and job.
2. Extend the splitting code to single-camera clips and to the three jobs.
3. Draw the few-label sets.
4. Check the labels and the scoring.
5. Get the independent review, fix what it finds, and write up the result.

## Log

- 2026-12-25 · Drafted. Nothing has run. Next: approval of the plan.

## Result

Not started.

## Owner

Not answered yet.
