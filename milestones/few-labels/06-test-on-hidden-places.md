# 6. Test it on places it has never seen, and record a demo

**Being prepared since 2026-12-26; not live.** It starts after milestone 5. Approved 2026-12-25.
Issue [#445](https://github.com/eoin-james-portfolio/aerial-search-lab/issues/445). Part of
[Find people in drone footage with few labels](../../initiatives/few-labels/initiative.md).

Every version is trained again and scored once at places that nothing has been trained, tuned or
scored on. The best model then goes into the tool, which is tried from its instructions alone.

Choices marked *provisional* can change until the first score at a hidden place.

## Claim

For each camera, the best version finds at least 5 more people per 100 at the hidden places than the
simple detector with the same few labels, averaged over the camera's hidden places, at 1 false
alarm per picture. (*Provisional*, proposed 2026-12-30: the plan sets no number here. 5 is the margin
of a win at the check-up places. It replaces an earlier guess that a new place costs at most 10 per
100, which a model no better than the simple detector could pass.) Whatever the answer, the scores
at the check-up and hidden places are reported side by side.

## Baseline

The simple detector with few labels, trained and scored in the same way.

## Measured how

- **Places:** pictures with a label file, without `210327_Airfield_FLIR_IR_8`, a copy of clip 6.

  | Place | Colour | with people | Heat | with people |
  |---|---|---|---|---|
  | Karen | 2,226 | 1,633 | 2,711 | 2,527 |
  | Airfield | 1,620 | 823 | 6,459 | 1,290 |
  | Everson | 1,473 | 1,335 | none | |
  | Mission | 363 | 325 | none | |

- **Versions:** each one with a full check-up score: the simple detector, DINOv2, DINOv2 that
  studied, and the best model with milestone 5's fixes. A version that was stopped is "Not reached".
- **Training:** each version's fixed recipe on the `final` lists, 60 labelled pictures from the four
  check-up places, draws 7, 8 and 9. The alert level is set on the 100 `final` tuning pictures.
- **Order:** every model, setting and alert level is saved and written in the Log before the first
  hidden picture is read. Then all versions are scored in one go, whatever comes out.
- **Score:** as at the check-up places: people found per 100 at 1 false alarm per picture and per 10
  pictures, mean of the places, with each place, the spread over repeats, people by size, and clips
  where nobody was found. The result at the alert level set beforehand is shown beside it, since
  that is what a user gets.
- **What it can show:** a pass is a good sign for new places, not proof. Heat has two places and Mission has one clip.
  Airfield was looked at closely while the two cameras were matched, so each place is reported on its own.

## The tool

- **Three fresh starts,** each by an AI agent that has only the written instructions, a new folder and
  a clip of about a minute. Passed: a marked clip within 15 minutes. The minimum has no time limit.
- **On a laptop with 24 GB of memory,** with other work stopped. The time is measured from the first
  command and includes the installation.
- **The model's file has to come from somewhere.** Putting it online is the owner's decision. Until
  then the tries copy it from this laptop, and the write-up says so.

## Done when

- The model for the tool and every setting are fixed before the test, and every version with a full
  check-up score is scored once.
- The tool is tried three times from its instructions.
- The recording and the write-up exist.

## Kill

A hidden place turns out to have been trained on, tuned on or scored earlier. Its score is then
reported as not hidden, and the rest is finished.

## Deadline

None.

## Deliverable

Final scores beside the check-up scores, a recording of the tool on a clip it has never seen, and a
write-up of what worked, what failed and why.

## Steps

1. Once milestones 2 to 5 have their runs: let a run train on the `final` lists, write the hidden
   places' lists, and write a runner that refuses to score one twice. Test all three on made-up
   places. No model reads a hidden picture yet.
2. Check every saved run, list and setting for a hidden place.
3. Train the final models and fix the alert levels.
4. Score every version once, and have the result checked by an agent that did not run it.
5. Try the tool three times, record it, and finish the write-up.

## Log

- 2026-12-27 · **Found: a run cannot train on the `final` lists yet.** `train-baseline` accepts only the
  four check-up places and needs a test list, which `final` does not have. The change waits until
  milestones 2 to 5 have their runs. A comparison accepts one detector's runs only when all were made
  with the same code, so changing the training code in between could spoil them.
  - Next: nothing before that. Blocked: step 1, by milestones 2 to 5.
- 2026-12-26 · **Step 2, first pass: no saved run names a hidden place.** The names of the four places
  were searched for in the 466 runs saved on the project's laptop, with their marks, and in every
  picture list, old and new. Only the label checks of milestone 1 name them; those were read by eye,
  not by a model. Not searched: runs saved only in the cloud. The search is repeated before the final
  test.
- 2026-12-26 · Test written before any version is finished. The counts come from the clip table made
  in milestone 1; no model has read these pictures.

## Result

Not started.

## Owner

Not answered yet.
