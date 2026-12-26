# 5. Cut the false alarms

**Being prepared since 2026-12-26; not live.** It starts after milestone 4. Approved 2026-12-25.
Issue [#444](https://github.com/eoin-james-portfolio/aerial-search-lab/issues/444). Part of
[Find people in drone footage with few labels](../../initiatives/few-labels/initiative.md).

The best detector so far marks some things that are not people, and some people twice. Up to
three fixes are tried on the tuning pictures. The check-up places are scored once, at the end.

Choices marked *provisional* can change until the first fix is measured on the best detector.

## Claim

With the fixes, the best detector of each camera finds more people at 1 false alarm per 10
pictures than without them, at the check-up places: the mean is higher and at least 3 of the 4
places gain, while people found at 1 false alarm per picture falls by at most 1 per 100. (The plan
sets no size for this gain. The goal is 40 people per 100; the minimum is 30.)

## Baseline

The best detector of each camera from milestones 2 to 4, without fixes. "Best" is the highest mean
at 1 false alarm per 10 pictures on the tuning pictures. Today it is the simple detector: 23.1 in
colour and 39.2 in heat at the check-up places ([milestone 2](02-first-tool.md)).

## Measured how

- **On the tuning pictures only:** four rounds, three draws, 100 pictures each, people found per 100
  at both false alarm levels. A round leaves one check-up place out and takes its pictures from the
  other three, so rounds share pictures: a gain in all four is not a gain at four places. The alert level is set again after each fix.
- **The three fixes, in this order** (listed before the first one runs):

  | Fix | What it does | Why | Cost |
  |---|---|---|---|
  | 1. Merge marks harder | Joins two marks that overlap less than today's limit of 0.5. Four rules: overlap 0.3 and 0.1, or more than half of the smaller mark covered, or both of the last two | In heat 33% of the false alarms are a second or loose mark on a person who was found | None: saved marks |
  | 2. Show it empty pictures | Adds pictures without people to its training (*provisional*: NOMAD's 500). Colour only: no heat pictures qualify | It has seen few rocks, gear and tree gaps | Training again |
  | 3. A second look | A larger model scores each mark again from a close-up. The code exists ([earlier milestone 06](../06-cut-false-alarms.md)) and has never finished a run | The detector is as sure of a rock as of a person | About 7 GPU hours, by the earlier estimate |

- **A fix is kept** if, on top of those kept before it, people found at 1 false alarm per 10
  pictures rises by at least 2 per 100 on the mean, and rises in at least 3 of the 4 rounds, and people found
  at 1 false alarm per picture falls by at most 1. The 2 is a guess, for the wobble of 12 runs.
- **Tuning pictures flatter:** the alert level and the fixes are both chosen on them. Only the
  check-up score counts as the result.
- **What a second mark costs:** two people standing close together can be merged into one. That
  shows up as a person missed.
- **Not tried: asking for the same mark in several pictures in a row.** The tuning pictures are
  single pictures, so it cannot be chosen on them. A rock also stays where it is.

## Done when

The best model per camera is chosen, its alert level is fixed, and it is scored once at the four
check-up places.

## Kill

None of the three fixes is kept. The best earlier model is then used.

## Deadline

None.

## Deliverable

False alarms and people found, before and after, with pictures of what is no longer marked and of
any person lost.

## Steps

1. Count what the false alarms are.
2. Choose the merging rule on the simple detector's saved marks, as a rehearsal. It is chosen again
   on the best detector's.
3. Find people-free heat pictures, or record that there are none.
4. When the best detector is known: the fixes in order, then the one score at the check-up places.

## Log

- 2026-12-26 · **Fix 2 is for colour only: no heat pictures qualify.** A picture qualifies when it is
  known to be empty without anyone labelling it, because training and tuning may use fewer than 200
  labelled pictures.

  | Source | Pictures without people | Usable |
  |---|---|---|
  | NOMAD, colour | 500, filmed with nobody there, by the archive's file list | Yes, licence CC BY 4.0 |
  | POP, heat | 0 of 8,768, by its label files | No |
  | RGBTDronePerson, heat | 7 of 6,125, by its label files | No |
  | [Caltech Aerial](https://github.com/aerorobotics/caltech-aerial-rgbt-dataset), heat | Some of 4,195, known only from masks drawn by hand | No; also non-commercial, and not named in the plan |

  - **NOMAD's are not here yet.** One was fetched and shows nobody; Google then refused the next six.
    The archive is 3.4 GB.
  - Heat keeps fixes 1 and 3.
  - Next: nothing before the best detector is known. Blocked: step 4, by milestones 3 and 4.

- 2026-12-26 · **What the simple detector's false alarms are.** Few labels, 12 runs for each
  camera, tuning pictures only, 1,200 pictures counted with repeats:

  | | Colour, 1 per picture | Colour, 1 per 10 | Heat, 1 per picture | Heat, 1 per 10 |
  |---|---|---|---|---|
  | Something else | 894 (74%) | 81 (67%) | 755 (62%) | 74 (57%) |
  | Second mark on a person | 165 (14%) | 22 (18%) | 254 (21%) | 45 (35%) |
  | Loose mark on a person | 105 (9%) | 13 (11%) | 148 (12%) | 10 (8%) |
  | Beside a person | 41 (3%) | 5 (4%) | 63 (5%) | 0 |

  - **Seen in the strongest ones,** by an AI agent, 24 crops in colour and 30 in heat. Heat: round
    warm patches such as rocks, sunlit branches and tree gaps, and the camera maker's logo in the
    corner. Colour: gear on the ground, a cart, tree trunks and gaps. At least one is a person
    without a label.
  - **Many are one object seen again and again,** so the counts are not independent.
  - Next: step 2.

- 2026-12-26 · **Rehearsal of fix 1: merging harder would be kept, for both cameras.** The rule
  above was written before this was run. The simple detector's saved marks, tuning pictures, people
  found per 100, mean of four rounds and three draws:

  | Rule | Colour, 1 per 10 | Colour, 1 per picture | Heat, 1 per 10 | Heat, 1 per picture |
  |---|---|---|---|---|
  | As now: overlap 0.5 | 33.3 | 72.5 | 48.5 | 71.6 |
  | Overlap 0.3 | 36.2 | 73.2 | 51.6 | 73.1 |
  | Overlap 0.1 | 35.3 | 71.1 | 51.7 | 73.1 |
  | Half of the smaller mark covered | 36.6 | 73.2 | 51.7 | 73.6 |
  | The last two together | 35.3 | 71.1 | 51.7 | 73.7 |

  - **Half of the smaller mark covered** gains 3.3 in colour and 3.2 in heat at the strict level.
    At the loose level the colour round without Carnation loses 2.9.
  - **The colour gain is shaky.** Two of its 12 runs give most of it: the median run gains 0.8, with
    a standard deviation of 5.5. In heat the median is 3.1 and the deviation 3.4. The 1,200 pictures
    are about 480 different ones, from 9 clips.
  - **Checked** by an agent with its own scoring script: the same figures for today's rule and this
    one. Setting the alert level on half of the pictures and scoring the other half leaves the gain
    at 3.4 and 3.7, so it does not come from that choice.
  - **Repeat it:** `tools/choose_merge.py --camera rgb --runs <folder of few-label runs>`. When two
    rules are level at the strict level, the better one at the loose level is chosen. This was added
    because heat has such a tie; there it picks the last two together, by 0.1.
  - **Not a result.** These pictures come from the places trained on, and the marks had already been
    merged once at 0.5. No check-up score was read. Milestones 2 to 4 keep today's rule, so
    that their comparisons stay as planned.
  - Next: people-free heat pictures (step 3). Blocked: step 4, by milestones 3 and 4.

## Result

Not started.

## Owner

Not answered yet.
