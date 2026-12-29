# 2. Build a tool that marks people in a drone clip

**Done, 2026-12-25 to 2026-12-29: partly met.** Approved 2026-12-25. Issue [#441](https://github.com/eoin-james-portfolio/aerial-search-lab/issues/441). Part of [Find people in drone footage with few labels](../../initiatives/few-labels/initiative.md).

A small, ordinary detector is trained twice at each place: with few labels, and with every
label. The first is the score later models have to beat. The second shows what thousands of
labels are worth.

## Claim

With every label the detector finds at least 5 more people per 100 than with few labels, so
there is a gap that better use of few labels could close.

## Baseline

The few-label detector is the baseline of the whole initiative. No earlier score is reused:
the places, lists and labels have changed since the earlier plan.

## Measured how

- **Lists:** only those of `few_labels.load_lists`. Training refuses the older folds, older
  checkpoints and boxes made by another model.
- **Model:** the repo's Faster R-CNN with a small MobileNetV3 backbone and COCO weights, on
  overlapping tiles at full resolution; heat tiles are enlarged twice. The design was chosen
  before this plan. That choice used earlier test pictures from Carnation (colour) and FHL
  (heat), so it is not fully blind.
- **Same settings for both amounts of labels, except training length.** 300 steps show a model
  only a small part of 6,000 to 10,000 pictures, which would make "every label" look weaker
  than it is. Each amount gets the same three tries: 300, 1,000 and 3,000 steps. The tries
  run at two places with one draw, and are compared on tuning pictures only. The length is
  then fixed for all places.
- **Runs:** two cameras, four check-up places, three repeats, two amounts of labels: 48
  runs. Repeat 1, 2 and 3 use draws 7, 8 and 9. With every label the training pictures stay
  the same, so its repeats differ in the training seed and the tuning pictures.
- **Score:** people found at 1 false alarm per picture and at 1 per 10 pictures, overlap 0.25,
  mean of the four places, with each place and the spread over repeats. This cutoff is read
  from the scored pictures, the same way for every version. Beside it: the result at the
  alert level fixed on the tuning pictures, people found at overlap 0.5, people found by
  size, clips where nobody was found, false alarms per minute, time per picture on the
  laptop, and model size.
- **A second mark on the same person counts as a false alarm,** because a reviewer sees two
  marks.
- **Hardest place:** the check-up place where the few-label detector finds the fewest people at
  1 false alarm per picture, mean of three repeats, for each camera.
- **Time and cost:** one run of each kind is timed before the batch, including a short DINOv2
  run on unlabelled footage. DINOv2 is also timed on the laptop.

## Done when

- A clip goes in and comes back marked.
- Both cameras are scored at four places, three repeats, with few labels and with every label.
- The hardest place is named for each camera.
- One run of each kind of training is timed, including a short DINOv2 run on unlabelled footage,
  and DINOv2 is timed on the laptop.

## Kill

Per camera: every label finds under 5 more people per 100 than few labels at 1 false alarm per
picture, even after smaller few-label sets are drawn once. That camera then leaves the
comparison.

## Deadline

None.

## Deliverable

The first marked clip, a table of scores to beat, and the measured cost of each kind of
training.

## Steps

1. Make training read the new lists, and refuse everything else.
2. Add the missing scores: alert level from tuning pictures, false alarms per minute, clips
   where nobody was found, people found at overlap 0.5.
3. Get both reviewed by an agent that did not write them, then reproduce one saved earlier
   score as a check that nothing else changed.
4. Time one run of each kind and set the batch against the free credit.
5. Choose the training length on tuning pictures, then run the 48 runs.
6. Put the detector in a simple tool and mark a clip.

## Log

- 2026-12-25 · Written before any training. The training length was added as a choice, because
  the earlier recipe used 300 steps whatever the number of labels. Next: step 1. Blocked:
  nothing.
- 2026-12-25 · **Step 1 done, step 2 in review.** `train-baseline --labels few|every` trains on
  the pinned lists (#475). A run also reports the result at an alert level fixed on the tuning
  pictures, beside the main score.
  - **Training length, how it is chosen:** each amount of labels gets 300, 1,000 and 3,000
    steps, with the tuning pictures scored every 100, 200 and 500 steps. These trials score only
    20 test pictures, to save GPU time, and are compared on the tuning pictures alone. They are
    scratch runs and are never quoted as results.
  - **False alarms per minute:** 5 pictures a second, except two flights with a faster rate in
    their file times. The rate of `200704_Baker_FLIR` is not known; 5 is assumed.
  - Next: time the trials on the GPU. Blocked: nothing.
- 2026-12-26 · **Trial rule, fixed before the first trial.**
  - **Places:** Mt Erie and Baker, draw 7, for both cameras. Carnation and FHL are left out
    because the detector's design was chosen on them.
  - **Choice:** people found at 1 false alarm per picture on the 100 tuning pictures, from the
    boxes of each run's best checkpoint, mean of the two places. The shortest length within 1
    person per 100 of the best is taken, for each camera and amount of labels.
  - **Known limit:** with every label, 3,000 steps show the model only 0.36 to 0.62 of its
    picture tiles once. If 3,000 wins there, a longer run could be better still, and the value
    of every label is a lower bound.
  - Eight Carnation clips were missing from the GPU storage and are being added. A GPU job
    now stops before training if a listed picture is missing.
  - Next: time the few-label trials. Blocked: nothing.
- 2026-12-26 · **DINOv2 timed (`tools/dinov2_timing.py`, smallest model, one T4 at about $0.72 an
  hour).** These are costs only; nothing trained is kept.

  | Kind of run | Seconds a step | GPU memory | 1,000 steps |
  |---|---|---|---|
  | Fine-tuning a DINOv2 detector, colour, 8 tiles | 0.46 | 4.3 GB | $0.09 |
  | The same, heat | 0.44 | 4.2 GB | $0.09 |
  | Learning from unlabelled footage, 32 pictures, both cameras | 0.61 | 10.3 GB | $0.12 |

  - **On the laptop's processor:** about 18 seconds for a 4K colour picture (72 tiles) and 3
    seconds for a heat picture (12 tiles). A one-minute colour clip read at 5 pictures a second
    would take about 90 minutes, so milestone 3 has to find a faster way to run it.
  - **Nothing else changed:** four saved runs of the earlier plan, scored again with today's
    code, give exactly their saved scores.
  - Next: the training-length trials. Blocked: nothing.

- 2026-12-26 · **First two of eight trial jobs timed (few labels, Mt Erie, draw 7), and the main
  runs costed.** Costs only: lengths are compared when all eight are in.

  | Seconds for one run | 300 steps | 1,000 steps | 3,000 steps |
  |---|---|---|---|
  | Colour | 415 | 685 | 1,251 |
  | Heat | 254 | 433 | 927 |

  - **The 48 main runs, estimated** at $0.72 an hour, with the larger test sets of the other
    places counted: about $9 if every run takes 300 steps, $11 at 1,000 and $16 at 3,000.
  - **Built:** `aerial-search mark` marks the people in a clip, and `tools/few_label_table.py`
    prints the results table and refuses missing or mixed runs.
  - Next: the other six trial jobs, then the lengths. Blocked: nothing.

- 2026-12-26 · **Training lengths chosen by the rule fixed beforehand.** All eight trial jobs
  finished. People found per 100 on the tuning pictures, at 1 false alarm per picture, mean of
  Mt Erie and Baker:

  | | 300 steps | 1,000 steps | 3,000 steps | Chosen |
  |---|---|---|---|---|
  | Colour, few labels | 76.4 | 76.7 | 70.4 | 300 |
  | Colour, every label | 68.4 | 79.0 | 74.3 | 1,000 |
  | Heat, few labels | 71.7 | 74.5 | 74.9 | 1,000 |
  | Heat, every label | 78.5 | 77.8 | 78.7 | 300 |

  - **Weak evidence:** one draw and 100 pictures a place. The two places disagree by up to 14
    people per 100, more than most gaps between lengths.
  - **These are not results.** Each run's best checkpoint was picked on the same tuning
    pictures, so the figures are flattering. Test pictures were not read.
  - **Early sign on the stop line:** at the chosen lengths, every label finds only 2.6 more
    people per 100 in colour and 4.0 in heat, where the line is 5. Only the main runs, on the
    test pictures, decide it.
  - **Main runs:** both amounts of labels in one job, 24 jobs, with four processes reading
    pictures in place of two. On the laptop, none and four gave the same model and marks.
  - **Cost:** the free credit stands at $12.97 used of $30. The main runs are estimated at $10.
  - Next: an independent check of the test, then the 48 main runs. Blocked: nothing.
- 2026-12-26 · **Test checked independently before the main runs.** The checker scored all 24
  trials again with its own code and got the same means and lengths. No clip or filming day is
  shared between a round's learning and test pictures. What it changed:
  - **Every label may be undertrained.** At the chosen lengths a model sees 12% to 16% of its
    colour tiles and 4% to 6% of its heat tiles, so its score is a lower bound for both cameras.
  - **Rule for a small gap, fixed before any main run (proposed).** If a camera's gap is under
    5, its 12 every-label runs are repeated at 3,000 steps before smaller few-label sets are
    drawn. Both gaps are reported. The stop line itself stays at 5 and is judged on the
    lengths chosen above until the owner agrees otherwise.
  - **Disclosed:** each place's tuning flight is also in that place's own test list, so 33 to 65
    test pictures of each place, 1% to 5%, helped to choose a length or will choose a checkpoint
    in another round. No model is tested on a picture that its own round used.
  - **Order:** one job for each camera runs first, because nine heat clips and two colour clips
    have not yet passed the footage check on the GPU machine.
  - Next: those two jobs, then the other 22. Blocked: nothing.

- 2026-12-26 · **Main runs started, and how to collect them.** All 24 jobs were launched from
  commit `13fc417c59878cede00f972e57a13bf8589552b3` by 03:32 UTC. They do not need the machine
  that launched them: in a small test, jobs still in the queue ran to the end after the local
  program was killed. Each job writes its results to the Modal volume
  `aerial-search-lab-results`.

  | Camera | Place | Draws | Modal app |
  |---|---|---|---|
  | rgb | Baker | 7, 8, 9 | `ap-QVumpS2dSFqHtGINA4kFmV` |
  | rgb | Carnation | 7, 8, 9 | `ap-mb7QuxZ8lhw9dXkn4Q0G2u` |
  | rgb | FHL | 7 | `ap-AvjM9jv2XfEqWMh1b0sZNe` |
  | rgb | FHL | 8, 9 | `ap-gtVMldqW1htW6ZrIPrhS5L` |
  | rgb | MtErie | 7, 8, 9 | `ap-uJibtp23EyKYM6xZgD41rq` |
  | thermal | Baker | 7, 8, 9 | `ap-nMQpWRVSBbF7Yk3rok9nb5` |
  | thermal | Carnation | 7, 8, 9 | `ap-q2aOrMOi323Bg6brJKSOfP` |
  | thermal | FHL | 7 | `ap-iiY2NonwsRKanU40kV6laY` |
  | thermal | FHL | 8, 9 | `ap-dtyBLCAztlvMckM8SEEcoj` |
  | thermal | MtErie | 7, 8, 9 | `ap-3MCBP3SKFbaw9VnKI4Fpq5` |

  - **Done and checked:** draw 7 at FHL, both cameras. All four runs load, give their saved
    scores again and include their weights. The month stood at $14.08 of $30 after them, and
    the other 22 jobs are estimated at $11.
  - **Collect** (outside the sandbox, from a clean checkout; one download at a time, because two
    of eight failed when run together):

    ```
    for c in rgb thermal; do for p in MtErie Baker Carnation FHL; do for s in 7 8 9; do
      n=$c-$p-s$s-13fc417-main; mkdir -p outputs/main/$n
      modal volume get --force aerial-search-lab-results \
        $n/few-labels-main/runs.tar.gz outputs/main/$n/runs.tar.gz
      tar -xzf outputs/main/$n/runs.tar.gz -C outputs/main/$n
    done; done; done
    uv run python tools/few_label_table.py outputs/main
    ```

  - **If a job is missing:** read `<name>/few-labels-main/log.txt` on the volume, check
    `modal app list` and the month's spend, then launch only that job again with
    `tools/modal_job.py` at the same commit and a new `--suffix`. A finished job is never run
    twice. No comparison is made until all 48 runs are in.
  - Next: collect, print the table, name the hardest places and apply the stop line and the
    proposed small-gap rule. Then mark a real clip from a place its model never saw, have the
    result checked independently, and close the milestone. Blocked: nothing.

- 2026-12-26 · **All 48 main runs are in, and both cameras fall under the stop line.** People
  found per 100 at 1 false alarm per picture, mean of four places (lowest to highest repeat):

  | Camera | Few labels | Every label | Gap | Hardest place, few labels |
  |---|---|---|---|---|
  | Colour | 53.6 (51.3 to 55.0) | 58.6 (57.0 to 59.8) | +4.96 | Carnation, 40.8 |
  | Heat | 66.6 (65.5 to 67.7) | 63.6 (62.6 to 65.1) | -3.03 | FHL, 55.7 |

  - At 1 false alarm per 10 pictures: colour 23.1 and 29.1, heat 39.2 and 30.1.
  - **Not a verdict yet.** The rule fixed before the runs applies: every label is trained again
    at 3,000 steps, and both gaps are reported. An independent check of these figures is
    running.
  - **One job ran twice:** Baker, colour, draw 9. Modal took the machine back before anything
    was saved, and the guard against repeated jobs wrongly refused the restart. The guard now
    compares the part of the job's id that a restart should keep; this has not met a restart.
  - **Cost:** the main runs took 13.3 GPU hours, about $11.60, at $0.87 an hour with the
    processors counted. The month stands at $24.60 of $30. The longer check is estimated at
    $4.45 for heat and $6.23 for colour, so heat runs now and colour on the next free credit.
  - Next: the longer check for heat (plan `few-labels-longer`), and a marked clip. Blocked:
    colour's longer check, by the credit.

- 2026-12-26 · **Main results checked independently: the numbers hold, the reading is narrower.**
  The checker recomputed every main and place score with its own matching code, and found no
  mixed-up run and no leak.
  - **Colour, +4.96, cannot be told from 5.** By draw: 5.29, 5.71 and 3.88. By place: Mt Erie
    9.6, Carnation 4.5, Baker 3.6, FHL 2.2. By the agreed rule it is just under the line; that
    is not evidence that the gap is too small. Every label is ahead in 11 of 12 pairs.
  - **Heat, -3.03, does not show that more labels hurt.** FHL alone makes it negative (-14.7);
    without FHL it is +0.9. The best explanation is too little training: at FHL the
    every-label models are unsure of small people even in their own training pictures (23% to
    29% found, against 32% to 60%), and their last checkpoint was the best in all three draws.
  - **Still open:** every label also changes the mix of places. Mt Erie gives 44% to 45% of the
    few-label boxes in the FHL round and 14% of the every-label boxes.
  - **No camera is dropped yet.** The agreed rule still asks for smaller few-label sets to be
    drawn once. The longer check cannot replace the main gap, and the better of the two is
    not to be reported alone.
  - **Corrected:** every-label colour models see 12% to 19% of their tiles, not 12% to 16%.
  - **The longer heat check is running** from commit
    `8553c6dbdece2834d56857099fccdaa1c33fcd48`, draws 7, 8 and 9, without the machine that
    launched it. Modal apps: MtErie `ap-wSfX36PXltXXTMwI2CegaA`, Baker `ap-Apk9jV7nYEknugNUW80RpE`, Carnation `ap-OLYVttzj402ATiA0kltnDq`, FHL `ap-gDvUFzE08xHKLatofNpKAE`.
    Collect as for the main runs, with folder names `thermal-<place>-s<draw>-8553c6d-longer`
    and plan `few-labels-longer`. The month's spend was $24.60 before it; it is estimated at $4.45.
  - Next: collect the heat check and compare it with the same few-label runs. With the next free
    credit: colour's longer check, then the smaller few-label sets. Blocked: both, by the credit.

- 2026-12-26 · **Longer heat check done: every label was undertrained, and its gap is still under
  5.** Twelve every-label runs at 3,000 steps, against the same twelve few-label runs. People
  found per 100 at 1 false alarm per picture:

  | Heat | Mean (lowest to highest repeat) | Gap | Mt Erie | Carnation | FHL | Baker |
  |---|---|---|---|---|---|---|
  | Few labels, 1,000 steps | 66.6 (65.5 to 67.7) | | 68.8 | 61.3 | 55.7 | 80.6 |
  | Every label, 300 steps (the agreed test) | 63.6 (62.6 to 65.1) | -3.03 | 67.9 | 63.2 | 41.0 | 82.3 |
  | Every label, 3,000 steps (the check) | 68.6 (67.9 to 68.9) | +1.96 | 74.0 | 67.0 | 52.3 | 81.0 |

  - **What it shows:** the deficit at 300 steps came mostly from too little training. FHL gained
    11 people per 100 and is still 3 behind few labels there. At 1 false alarm per 10 pictures
    the two are level, 38.7 and 39.2.
  - **What it does not show:** that every label cannot do better. Three thousand steps show at
    most 62% of the heat tiles, and few labels got no longer runs of their own.
  - **Lesson:** the length was chosen on 0.2 people per 100, from one draw at two places. FHL,
    where it mattered, was not among them.
  - **First marked clips** (Mt Erie, few labels, draw 7, a place the models never saw, alert
    level fixed on the tuning pictures for 1 false alarm per picture):

    | Clip of 172 pictures | People found | False alarms per picture | Seconds per picture, laptop |
    |---|---|---|---|
    | Colour, `210417_MtErie_Enterprise_VIS_0007` | 222 of 294 | 0.85 | 4.34 |
    | Heat, `210417_MtErie_Enterprise_IR_0008` | 179 of 292 | 1.88 | 0.69 |

  - **Model size:** 76 MB.
  - **Cost:** the month stands at $29.20 of $30, so no GPU job fits before the credit renews.
  - Next: prepare what needs no GPU for milestone 3. With new credit: colour's longer check
    (about $6.23), then the smaller few-label sets the stop line asks for. Blocked: both, by
    the credit. No camera is dropped until then.

- 2026-12-27 · **Smaller few-label sets fixed before any score, and the last runs move to Kaggle.**
  The owner allowed Kaggle's free GPU hours for this milestone's last runs only.
  - **Smaller set:** every second picture of each few-label draw, so 30 in place of 60, 10 from
    each learning place. Tuning and test pictures, settings and training length stay the same.
    Three draws at four places for both cameras: 24 runs, plan `few-labels-fewer`.
  - **How it is judged:** the gap is people found with every label, at the length chosen before
    the main runs, less people found with 30 pictures. Under 5 per 100 at 1 false alarm per
    picture, the camera leaves the comparison. At 5 or more, it stays, with 30 pictures as its
    few-label amount (proposed: the plan does not say which amount is then used). The gap
    against the longer runs is reported beside it.
  - **The bar is uneven.** The gaps with 60 pictures are 4.96 in colour and -3.03 in heat. Colour
    stays if 30 pictures find 0.04 fewer people per 100 than 60 did, which chance alone can do.
    Heat needs about 8 fewer. The spread over repeats is reported with each gap.
  - Next: colour's longer check on Kaggle, 12 runs, then these 24. Blocked: nothing.

- 2026-12-27 · **Colour's longer check has started on Kaggle: 4 of 12 runs are in.** Draw 7 at all
  four places, from commit `8553c6d`, complete and clean, for 2.8 of the 30 free hours. Draws 8
  and 9 are queued as `aerial-search-lab-fl-longer-rgb-s8` and `-s9`.
  - **The verdict tool is written before its scores exist.** `tools/label_gap.py` applies the rule
    above and refuses missing, mixed or mislabelled runs. On the real heat runs it gives the two
    gaps already in this Log, -3.03 and +1.96.
  - Next: collect draws 8 and 9, then start plan `few-labels-fewer`. Blocked: nothing.

- 2026-12-27 · **Handover: what is running, and the steps left in this milestone.**
  1. **Collect draws 8 and 9** when `kaggle kernels status` says complete: `kaggle kernels output
     eoinmcjames/aerial-search-lab-fl-longer-rgb-s<draw> -p <folder>`, then unpack
     `runs.tar.gz`. Draw 7 is collected, in the folder `longer-rgb-s7` beside the main runs.
  2. **Start the 24 runs on 30 pictures,** one job for each draw, at most two jobs at once.
     All three use the same full commit, on `main` at `7e5cd10` or later:
     `uv run python tools/kaggle_push.py <commit> fl-fewer-s<draw> --plan few-labels-fewer
     --folds MtErie Carnation FHL Baker --seeds <draw> --cap 12000`. Their time is not
     measured yet, so the first job shows whether the free hours are enough.
  3. **Apply the stop line** for each camera with `tools/label_gap.py`. Its `--longer` folder
     holds all three draws of that camera.
  4. **Have the result checked** by an agent that did not run it, write it up, close the milestone.
  - **Limits:** Kaggle's free hours are for this milestone's runs only. Milestone 3 waits for
    Modal's credit, which stood at $29.20 of $30 used.
  - Next: step 1. Blocked: nothing.

- 2026-12-29 · **Colour's longer check is in and checked: three times more training did not help.**
  Twelve every-label runs at 3,000 steps from commit `8553c6d`, against the same few-label runs.
  People found per 100 at 1 false alarm per picture:

  | Colour | Mean (lowest to highest repeat) | Gap | Mt Erie | Carnation | FHL | Baker |
  |---|---|---|---|---|---|---|
  | Few labels, 300 steps | 53.6 (51.3 to 55.0) | | 66.5 | 40.8 | 42.0 | 65.2 |
  | Every label, 1,000 steps (the agreed test) | 58.6 (57.0 to 59.8) | +4.96 | 76.1 | 45.3 | 44.1 | 68.8 |
  | Every label, 3,000 steps (the check) | 55.9 (54.9 to 56.9) | +2.30 | 76.2 | 45.6 | 39.5 | 62.3 |

  - **Independent check: the scores hold.** A separate agent matched every mark again with its own
    code and got the same figures. All 12 runs are complete, and no test place is in training.
  - **The gap is known only roughly.** A rough 95% range, from the same check: the mean of
    the four places' gaps, plus or minus 3.18 standard errors (t, 3 degrees of freedom):

    | | Agreed test | 3,000 steps |
    |---|---|---|
    | Colour | -0.2 to 10.1 | -7.4 to 12.0 |
    | Heat | -15.6 to 9.6 | -4.9 to 8.8 |

    Every range includes both 0 and 5. Without Mt Erie, colour's gap is 3.4 in the agreed test
    and -0.2 in the longer one.
  - **One unstable run.** Baker, draw 9, fell from 69.9 to 54.2 with longer training. Its settings
    are right and its tuning pictures gave no warning. It is kept.
  - **The runs on 30 pictures have no score.** Both jobs stopped before training, because nine heat
    clips were never copied to Kaggle. Colour's jobs for draws 7 and 8 were queued again without
    heat, and were still waiting when this was written.
  - **Proposed: close the milestone without those runs.** Everything under "Done when" is met. Both
    cameras are under the agreed line, so by the agreed rule the 30-picture runs still decide
    whether either leaves. Without them both stay in, which favours heat most: it would need about
    8 fewer people found. The proposal came after the scores were seen.
  - **Closed.** The owner agreed on 2026-12-29 to close without the 30-picture runs. If colour's
    queued jobs finish, their scores are added here and decide nothing.
  - **Added later that day: colour with 30 pictures, draws 7 and 8.** 54.0 and 50.7 people found
    per 100, from the scores the eight runs saved (`rgb-<place>-fewer-seed7` and `-seed8`, all
    `completed`, commit `cfd0510a22c5f668729db4a8ff4db46936ddb16e`). Draw 9 was not run, so there is no mean to compare.
  - Next: milestone 3. Blocked: nothing.

## Result

Partly met. The tool marks clips and both cameras have scores to beat. The claimed gap of at least
5 was not shown for either camera, and four places are too few to rule it out.

| People found per 100, 1 false alarm per picture | Few labels | Every label | Gap | Every label, 3,000 steps | Gap |
|---|---|---|---|---|---|
| Colour | 53.6 | 58.6 | +4.96 | 55.9 | +2.30 |
| Heat | 66.6 | 63.6 | -3.03 | 68.6 | +1.96 |

| Done when | Result |
|---|---|
| A clip comes back marked | Met: 222 of 294 people found in a colour clip, 179 of 292 in a heat clip |
| Both cameras scored at four places, three repeats, both amounts of labels | Met: 48 runs, and 24 longer ones |
| Hardest place named | Met: Carnation in colour (40.8), FHL in heat (55.7) |
| Training and DINOv2 timed | Met, see the Log of 2026-12-26 |

**Independent check: partly.** The scores are right and no fault was found. The gap was not shown,
and the agreed follow-up was dropped after the scores were seen.

**What it does not show.**
- Both cameras fell under the agreed line of 5. The follow-up with 30 pictures was not completed, so
  whether either should have left the comparison is undecided. Both stay in.
- Every gap's rough 95% range over the four places includes both 0 and 5.
- Few labels got no longer runs of their own.

**Reproduce the table,** on the saved runs: `uv run python tools/few_label_table.py outputs/main`
for the first three columns. For the 3,000-step columns, run it on a folder that holds the 24
few-label runs of `outputs/main` and the 24 longer runs.

## Owner

Not answered yet.
