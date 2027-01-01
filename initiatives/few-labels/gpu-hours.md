# GPU hours used

Every GPU job of this initiative up to 2026-12-30, with what it gave. Kaggle's figures are the
length of each job, read from its log. They add up to 29.4 hours, which is what Kaggle's weekly
quota shows as used. Modal bills in dollars; hours are worked out at $0.87 an hour, the rate
measured on the main runs (13.3 hours for $11.60).

| Where | Date | Jobs | Hours | Cost | What it gave |
|---|---|---|---|---|---|
| Modal | 26 Dec | Eight trials of how long to train the small detector | 4.9 | $4.25 | Training lengths for the main runs |
| Modal | 26 Dec | 48 main runs of the small detector | 13.3 | $11.60 | The scores to beat, in both cameras |
| Modal | 26 Dec | 12 longer runs with every label, heat | 5.3 | $4.60 | 63.6 to 68.6 people per 100 |
| Kaggle | 27 Dec | 12 longer runs with every label, colour | 8.2 | free | No help: 58.6 to 55.9 |
| Kaggle | 27 Dec | Two jobs with 30 labelled pictures, both cameras | 0.1 | free | **Lost:** heat footage was missing |
| Kaggle | 29 Dec | Eight runs with 30 labelled pictures, colour | 2.7 | free | **Decided nothing:** the third repeat was dropped |
| Kaggle | 29 Dec | Four DINOv2 jobs | 0.4 | free | **Lost:** out of GPU memory |
| Modal | 26 to 30 Dec | DINOv2 timing and memory checks | 0.5 | $0.46 | Running costs, and proof of the memory fix |
| Kaggle | 29 Dec | Six DINOv2 runs of 300 steps, colour | 3.3 | free | 48 of 100 people on tuning pictures |
| Kaggle | 29 to 30 Dec | Six DINOv2 runs of 1,000 steps, colour | 7.1 | free | 70 of 100 |
| Kaggle | 30 Dec | DINOv2 runs of 3,000 steps, colour | 7.5 | free | **Lost:** stopped by a time limit with three runs finished and none saved |

**In all: 53.4 hours.** 31.7 went on the small detector's scores, 11.0 on DINOv2's first scores and
its checks, 2.7 decided nothing and 8.0 were lost. One hour in five gave no result.

Modal's bill for December is $29.62 of the $30 credit. Another $8.50 of it paid for the last trials of
the plan before this one, on 25 December, and the rest for small checks. They are not in the table.

## What wasted time

- **The lost 3,000-step job.** Results were saved only when a whole job ended, and the time limit
  left too little room for scoring. Each run is now saved as it ends (#568).
- **Scoring, not training.** A 300-step DINOv2 run took 63 minutes, of which training was about 11.
  Scoring a 4K picture has since been cut from 7 seconds to 2.9 (#566).
- **Jobs sent before a short check.** The memory failures and the missing footage would both have
  shown in a run of a few minutes. A short check on the same kind of GPU now comes first.

## What comes next

- Modal's credit renews on 1 January. The 3,000-step runs go first, at about $19 of the $30.
- Kaggle's free hours renew on 2 January. Colour's full score at the four places uses them.
