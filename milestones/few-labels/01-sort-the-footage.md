# 1. Sort the footage into learning and testing places, and check the labels

**Closed 2026-12-25, partly met.** Approved 2026-12-25. Issue [#440](https://github.com/eoin-james-portfolio/aerial-search-lab/issues/440). Part of [Find people in drone footage with few labels](../../initiatives/few-labels/initiative.md).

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
- 2026-12-25 · **Handover: milestone 1 is part-done and passes to a new session.**
  - **Done:** steps 1 to 3 (clip list, place jobs, few-label sets, and the guard that
    refuses mixed lists), on branch `feat/440-footage-jobs`, pushed and **not merged**: it
    needs the independent review first. It is about 1,300 lines, so it must be split; each
    of its commits is under 400 lines. The scoring check is done and merged (#450, #451):
    the code equals the hand count on all 20 pictures, at overlap 0.25 and 0.5.
  - **Part-done, label check:** 67 of 400 pictures looked at (65 colour, 2 heat), in
    alphabetical order of place, so there is no verdict. Colour so far: 119 correct, 21
    missed, 2 wrongly boxed, 24 unclear, a rate of 14 to 16%, 95% range 2 to 34%. 18 of the
    21 missed are distant skiers, 20 to 35 px tall, in two Baker pictures; without them the
    rate is 4%. The sample is fixed (seed 20261225). Sheets, judgements, scripts and a
    README are in `outputs/few-labels/label-check/` of the main checkout (git-ignored).
  - **Part-done, public datasets:** all four licences are CC BY 4.0 at their source;
    RGBTDronePerson's code repository also names Apache 2.0. Three are downloaded and
    unpacked on the Modal volume `aerial-search-lab-public`, and a sample of each was
    looked at (20 pictures of SARD and POP; 40 of RGBTDronePerson, 24 of them heat):

    | Dataset | Colour | Heat | Seen in the sample |
    |---|---|---|---|
    | POP | 0 | 8,768 | From above, people visible, few different scenes |
    | RGBTDronePerson | 6,125 | 6,125 | From above at a slant, mostly city streets, tiny people, many night pictures |
    | SARD | 1,983 | 0 | From above at a slant, grass, rocks and tracks. **Leave out its `Corr` folder:** 3,904 copies with added fog, frost, snow or blur |

    So heat has about 14,900 usable public pictures, and milestone 4 can run for heat.
    NOMAD (42,825 colour by its authors' count) is not downloaded: its Google Drive folder
    has no archive of the pictures and more files per folder than `gdown` can fetch. The
    sheets, scripts and counts are in `outputs/few-labels/public-datasets/` of the main
    checkout (git-ignored).
  - **Not started:** the independent review, the map of places, the write-up.
  - **To settle, with a suggestion:** (1) a second mark on the same person counts as a false
    alarm in the code; the plan says "a mark on something that is not a person". Keep the
    code's rule and say so in the plan, because a reviewer sees two marks. (2) The code
    picks the cutoff on the scored pictures, while the plan fixes alert levels on tuning
    pictures. Report the first for the goals and the second beside it. (3) Whether distant
    people of 20 to 35 px count as clear. Decide before looking at more pictures, because it
    decides the colour verdict. The code does not yet report false alarms per minute, clips
    where nobody was found, or people found at overlap 0.5.
  - **Choices and why:** 60 training pictures sit near the top of the plan's 30 to 70 and
    leave the total at 160, under 200. Seeds 7, 8 and 9 are the ones earlier work used. The
    tuning flight is the smallest one at each place, so that training keeps the most
    footage; Baker colour then trains from a single clip. The three draws share no training
    picture, so they are spread evenly and are not independent random samples.
  - **Traps:** `220109_Baker_Enterprise_IR_2` has 609 empty label files although people are
    in view. A folder's `classes.txt` is not a label file. 475 pictures, all at Skookum
    Creek, Sudden Valley and Airfield, have a box fully outside the picture. Carnation FLIR
    1 and 2, and 3 to 7, are single recordings cut into files. The older `select_records`
    still reads the old folds: training must use `few_labels.load_lists`. WiSARD keeps 5
    pictures per second, so 1 false alarm per picture is about 300 per minute. The Mac had
    15 GB of free disk space on 2026-12-25, so large downloads go to a Modal volume.
  - **Next:** review and merge the footage branch, settle point 3, then finish the label
    check. Blocked: nothing.
- 2026-12-25 · **Rule for distant people, set before any further picture is opened.** A
  person counts as clear when their shape can be recognised, enlarged if needed, whatever
  their size. A speck with no recognisable shape is unclear. In heat, a warm spot that
  neighbouring pictures show to be a person also counts.
  - **Why:** the dataset does label people this small. At the four check-up places 4,799 of
    25,092 colour boxes (19%) have a long side of 35 px or less; at Carnation and FHL it is
    30% and 28%. A model that finds an unlabelled one is charged with a false alarm, so
    leaving them out would hide a fault that changes scores.
  - **Set late:** 67 pictures had been judged, and 18 of the 21 missed people were distant,
    so the effect on the colour rate was known. A note that people about 20 px tall count
    was written two minutes after those 18 were noted, so it was not fixed in advance
    either. The rule is the stricter choice for the labels. The two ski pictures and the two
    pictures with far specks are judged again under it.
  - **Both ways:** the rate is also given without distant people, meaning a long side of 35 px
    or less in a picture scaled to 1,920 px wide (12 px in a heat picture 640 px wide). That
    second rate leaves out the boxed ones as well as the missed ones. The earlier 4% left out
    only the missed ones. The rate with distant people decides Kill.
  - Next: judge the other 333 pictures, then judge 20 again blind. Blocked: nothing.
- 2026-12-25 · **First label check finished: colour passes narrowly, heat does not.** All 400
  pictures are judged; 20 of them were judged again blind, with the same counts on all 20.

  | Camera | Correct | Missed | Wrongly boxed | Unclear | Rate, 95% range | Without distant people |
  |---|---|---|---|---|---|---|
  | Colour | 410 | 34 | 11 | 36 | 9.9%, 4.9 to 16.1% | 4.6%, 2.1 to 7.4% |
  | Heat | 288 | 46 | 1 | 10 | 14.0%, 9.0 to 19.5% | 11.7%, 6.7 to 17.4% |

  - **Colour is on the line:** one more fault would make it 10.1%. Two Baker ski pictures hold
    18 of the 34 missed people.
  - **Cause in heat:** labelling stops part of the way through a clip while people stay in view.
    `220109_Baker_Enterprise_IR_1` has no boxes from frame 2051, `210924_FHL_Enterprise_IR_0404`
    none from frame 216, and `220109_Baker_Enterprise_IR_2` none at all. They hold 32 of the 46
    missed people.
  - **Same fault in colour:** `210924_FHL_Enterprise_VIS_0407` has no boxes from frame 869, with
    three people in view.
  - **Kill rule, step 1, fixed before the fresh sample is drawn:** for heat, the unlabelled
    stretches of those three clips are removed, 1,939 pictures; the labelled parts stay. The
    colour stretch, 166 pictures, is removed too, and colour is not sampled again.
  - Next: a fresh sample of 200 heat pictures from what is left (seed 20261227), judged by the
    same rules. Over 10% ends heat. Blocked: nothing.
- 2026-12-25 · **Label check done: both cameras stay.** In the fresh heat sample 6.5% of people
  are missed or wrongly boxed (21 of 322, 95% range 3.8 to 9.5%); 3.4% without distant people.
  Colour stays at 9.9% from the first sample.

  | Fresh heat sample | Correct | Missed | Wrongly boxed | Unclear | Rate |
  |---|---|---|---|---|---|
  | Airfield | 8 | 0 | 0 | 1 | 0% |
  | Baker | 70 | 4 | 0 | 1 | 5.4% |
  | Carnation | 31 | 6 | 0 | 0 | 16.2% |
  | FHL | 57 | 2 | 2 | 0 | 6.6% |
  | Karen | 47 | 0 | 0 | 0 | 0% |
  | Mt Erie | 88 | 7 | 0 | 1 | 7.4% |

  - **Second look:** the same counts on 18 of 20 pictures. In the other two, one judge saw two
    people in a box and the other saw one.
  - **Most common fault left:** one box around people who stand close together
    (`200704_Baker_FLIR_IR_1`, `210417_MtErie_Enterprise_IR_0008` and
    `210529_Carnation_Enterprise_IR_0024`). A model that marks each of them is charged a false
    alarm.
  - **Limits:** the judges were AI agents, and pictures from one clip resemble each other, so
    the ranges are likely too narrow. Colour is too close to 10% to call its labels good.
  - **Doubled boxes:** at the check-up places, two boxes that overlap by 0.8 or more now count
    as one person (#365), set before any score exists.
  - Next: merge the sorting code, then the map of places and the write-up. NOMAD, the fourth
    public dataset, is still not downloaded. Blocked: nothing.
- 2026-12-25 · **Sorting code reviewed and merged; two faults in the labels fixed.**
  - **Independent review:** an agent that did not write the code found no way for a test place
    to reach training, and its own scorer agreed with the code on 400 random cases. It found
    two holes in the guard, both fixed and read again. It planted 21 faults in the code; the
    tests caught 19, and the other two are each caught by a second check.
  - **Doubled boxes (#365):** two boxes that overlap by 0.8 or more count as one person. The
    test lists lose 180 boxes. About 20 clear doubles just under 0.8 stay, because the same
    limit would also join a real group; they can cost a perfect model at most 0.2%.
  - **Baker heat (#470):** a person in the foreground of `220109_Baker_Enterprise_IR_1` loses
    their box at frame 2031, 20 pictures before the last box ends. Those 20 pictures are left
    out. None was in the fresh sample, so its 6.5% stands.
  - **Known limits:** `210924_FHL_Enterprise_IR_0404` frame 215 and
    `220109_Baker_Enterprise_IR_1` frame 324 each miss a clear person and stay in the lists.
    Airfield heat clip 8 is a copy of clip 6, so milestone 6 leaves it out.
  - **NOMAD:** its folder lists 42,825 pictures of 100 people, at five heights, which matches
    the paper. It now also holds zip files, about 280 GB, but Google refuses every file,
    single pictures included, because its download limit is used up. It is counted but **not
    downloaded and not looked at**. It has colour only, so it does not affect whether heat
    can run. It is tried again before milestone 4, the first one that uses it.
  - Next: an independent check of the result, then milestone 2. Blocked: nothing.
- 2026-12-25 · **Colour has to be checked again. Rule and removal fixed before the fresh sample
  is drawn.** An independent check of this milestone found that the colour pass (9.9%) does not
  hold.
  - **Why:** three people in two Baker ski pictures, cut by the picture's edge or half hidden,
    were called unclear. The heat judges had counted people showing as little as missed. With
    the three counted, colour is 48 of 458, 10.5%, over the 10% limit. The blind second look at
    colour could not have shown this, because it held no picture with a fault.
  - **At the check-up places alone** colour is worse: 32 of 210, 15.2%.
  - **Rule for people cut off or half hidden, the same for both cameras:** a person counts as
    clear when a part of the body can be named in the picture itself, such as a head, an arm or
    two legs, whatever its size. If no part can be named, the person is unclear. The rate is
    also given with every unclear person counted as missed.
  - **Kill rule, step 1, for colour:** the stretches with unlabelled people in two clips are
    removed. `220109_Baker_Enterprise_VIS_1` shows a crowd of unlabelled skiers in frames 522 to
    797 (276 pictures); `210924_FHL_Enterprise_VIS_0407` from frame 869 was removed earlier.
  - **Heat:** `220109_Baker_Enterprise_IR_1` films the same slope at the same moment, so the
    same frames are removed, and with them two single pictures that miss a clear person: its
    frame 324, and frame 215 of `210924_FHL_Enterprise_IR_0404`. The fresh heat sample held
    none of these pictures, so its 6.5% stands.
  - Next: a fresh sample of 200 colour pictures from what is left (seed 20261228), judged by the
    same rules. Over 10% ends colour. Blocked: nothing.
- 2026-12-25 · **Colour passes its second check: 6.5% of people missed or wrongly boxed, limit
  10%.** Fresh sample of 200 pictures from 11 places: 400 right, 20 missed, 8 wrong boxes. Range
  4.1 to 9.2% when pictures are drawn again, 4.2 to 8.8% when whole clips are.
  - **Second look:** two new judges, not told the first answers, judged all 44 pictures with a
    fault or an unclear person and 20 clean ones. The rate is 6.1% with their answers in place
    of the first, and 6.8% with the harsher answer each time. None of the 20 clean pictures
    gained a fault.
  - **What the rate leaves out:** 26 people too hidden to decide, most of them patches of colour
    through leaves. If each were a missed person, the rate would be 11.9%, over the limit.
  - **By place:** the check-up places together 6.0% (12 of 199, range 2.5 to 10.3%): Baker 0,
    Mt Erie 6.0%, FHL 7.3%, Carnation 9.7%. The worst place is Skookum Creek, 14.5%: 8 boxes that
    are specks on the ground or outside the picture.
  - **More of the Baker colour clip removed (206 pictures).** A review made without sight of the
    fresh sample found skiers again from frame 865, and a person by a sled without a box in 1809
    to 1849 and 1857 to 1890. A second check, made after the sample was judged, found that the
    skiers stay in view on and off until about 991, so 865 to 995 is removed. None of the 200
    sampled pictures is among them: no judgement is dropped, the rate is unchanged, and the
    sample is also a fair draw from what is left.
  - **What stays in:** short cases, of ten pictures or fewer, where only a hat, an arm or legs
    show at the picture's edge without a box, such as frames 1730 to 1732 and 1786 to 1795 of
    that clip. They are the kind of fault the 6.5% counts.
  - **Heat, correction:** the heat camera shows the skiers as specks at most. Its pictures of the
    crowd, frames 522 to 797 and 865 to 885, are left out as a precaution (297 pictures), not
    because a clear person is missed. Frames 886 to 995 stay in for heat: they show specks at
    most, and one of them is in the fresh heat sample.
  - Next: train on the new lists (milestone 2). Blocked: nothing.
- 2026-12-25 · **Milestone closed, partly met.** The independent checker of the colour result says
  that it holds. NOMAD was tried again and is still refused by Google.
  - **Correction:** the note of 5 labelled pictures a second is right for most clips only. The
    file times show 7.2 a second for `200910_Carnation_FLIR` and 7.5 for `200929_Karen_FLIR`.
  - Next: milestone 2. Blocked: nothing.
- 2026-12-26 · **After closing: NOMAD can be downloaded, and SARD's 16 extra pictures were looked
  at.** Google no longer refuses the files. The result below stands as it was at closing.
  - **NOMAD:** the archives' contents lists hold 42,825 pictures, the authors' count, and 500 more
    without people. The whole set is about 300 GB. One picture from the middle of each of the 500
    clips (100 people, five heights) was fetched, 3.2 GB, because pictures of one clip look
    alike. In 24 drawn at random: woods, snow, beach, farmland, wetland and buildings.
  - **SARD:** 16 more pictures, drawn at random without the `Corr` folder. All 16 are usable drone
    views of grass, woods, rocks and tracks, most with people.
  - The pictures and the scripts are in `outputs/few-labels/public-datasets/` of the main
    checkout (git-ignored).
  - They were looked at by an AI agent.

## Result

Partly met. Places are kept apart and the labels of both cameras pass their limit, after the
stretches where people have no box were left out. One of the four public datasets could not be
downloaded.

| Done when | Result |
|---|---|
| One file lists every clip with its place and job, and mixed lists are refused | Met: 80 clips, 12 places, 56,130 pictures in `clips.tsv`; the guard's tests plant each kind of leak |
| The few-label sets are fixed | Met: 60 training and 100 tuning pictures, three draws for each check-up place and camera and three for the final test, pinned in `few_labels.tsv` |
| Labels checked, at most 10% missed or wrongly boxed | Met on a second sample for both cameras, see below |
| The code's score equals the hand count | Met: 20 of 20 pictures, at overlap 0.25 and 0.5 |
| Public datasets counted | Partly: SARD, POP and RGBTDronePerson are downloaded, counted and looked at. NOMAD is counted from its file list only |
| Reviewer's faults fixed and read again | Met |

| Labels: people missed or wrongly boxed | First sample | Fresh sample, after leaving out unlabelled stretches | Range | Check-up places alone |
|---|---|---|---|---|
| Colour | 10.5% (48 of 458) | 6.5% (28 of 428) | 4.1 to 9.2% | 6.0% (12 of 199) |
| Heat | 14.0% | 6.5% (21 of 322) | 3.8 to 9.5% | 7.9% |

Colour's first sample was recorded as a pass at 9.9%. The independent check of this milestone
showed that it was not one, so colour was checked again under a rule written down first. Two
things changed between the colour samples: the unlabelled stretches were removed, and the rule
for people cut off or half hidden was fixed. The fall from 10.5 to 6.5% is not all due to the
removal.

**Independent check: the result holds.** The checker viewed all 200 fresh colour pictures. It
would count about six of the undecided people as missed, which gives 7.8%, still under 10%, and
found no clear miss in the 156 pictures judged clean.

**What it does not show.**
- People too hidden to decide are not in the rates. In colour there are 26; if each were a
  missed person, colour would be at 11.9%. That is not a ceiling: a few patches of colour were
  read as a bag and not counted at all, and some boxed people seen only in part count as right.
- Places differ. In colour the worst is Skookum Creek, a place for study without labels, with
  14.5%: 8 boxes that are specks on the ground or outside the picture.
- Heat's range is 1.5 to 13.7% when whole clips are drawn again instead of pictures, so heat may
  still be over 10%. The colour range at the check-up places also reaches just past 10%.
- The judges were AI agents.
- Of the SARD pictures looked at, only 4 are ones that can be used. 16 more are looked at before
  milestone 4.

**Reproduce the lists:**
`uv run aerial-search few-label-lists data/raw/wisard-full data/manifests/few-labels`
stops with an error if any list differs from its pin.

## Owner

Not answered yet.
