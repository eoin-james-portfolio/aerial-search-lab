# How good is good enough?

A draft finish line for version 2 of the detector, and what the evidence says
about it. **Draft: the numbers are not approved.** Written 2026-12-22.

## Answer

- "People found" means little without the number of false alarms beside it.
- The current score allows one false alarm per picture. At two pictures a second,
  that is about 120 a minute, and the same rock can count many times.
- With one false alarm per ten pictures, the current detector finds far fewer
  people:

| Milestone 04 detector, mean of 4 sites and 3 seeds | 1 false alarm per picture | 1 per 10 pictures |
|---|---|---|
| Colour camera | 50% | 24% |
| Heat camera | 41% | 13% |

Worst site at one per picture: colour 37% (FHL), heat 4% (Carnation). At one per
ten: colour 14% (FHL), heat 0.6% (Carnation).

## Draft finish line

| | Draft | Basis |
|---|---|---|
| People found, mean of the sites | 80% | A starting guess. No published requirement was found |
| People found, worst site | 60% | A starting guess. Scores fall at new places, so the worst site is always shown |
| False alarms | Reported at 1 per picture and 1 per 10 | The final limit should be false alerts per minute of flight |
| Later | People found at least once in a pass | Closer to what a search needs. WiSARD does not say which boxes are the same person, so this needs tracking or new footage |

## What the sources say

Only pages that were read in full text or abstract are used.

- **False alarms wear out trust.** Too many can cause suggestions to be
  "mistrusted and ignored" ([Pyrrö et al., 2021](https://arxiv.org/abs/2111.09406)).
- **Missing someone is worse.** A heat-camera field trial calls false alarms
  "clearly less important than false negatives", and says a few can be tolerated
  so long as nobody is missed
  ([Burke et al., Liverpool John Moores University](https://researchonline.ljmu.ac.uk/id/eprint/11583/)).
- **Boxes need not be tight.** Ground teams search the exact spot, so finding
  matters more than placing (Pyrrö et al.). This supports `ap_iou25`.
- **New places are harder.** In one study, alarm thresholds set at one location
  gave 1.7 to 3.4 times the intended false alarms at new ones
  ([Venkat and Anjali, 2026](https://arxiv.org/abs/2611.20127)).
- **Another detector for scale.** The same study reports 54.5% of people found at
  0.14 false alarms per picture for a small standard detector on another
  heat-camera dataset. Different footage, so not a direct comparison.

## Relevant to running on or beside a drone

From the same 2026 study, for version 3:

- Its best settings from high up needed 4 to 24 looks per 4K picture. The
  milestone 04 detector needs 72.
- Sending only 16 small crops per picture to a computer on the ground took about
  2.5 Mbit/s at two pictures a second. A larger model there raised people found
  from 44.9% to 53.7%.
- So a third layout exists beside "all on the drone" and "stream everything": a
  small model on the drone picks places to look, and a larger one on the ground
  decides.

## Not found

- What false-alarm rate search teams accept, per picture, minute or flight.
- How often people reviewing drone footage miss someone.
- A search agency's requirement for a detector.

A conversation with a search and rescue team would answer these better than more
reading.
