"""Twenty made-up pictures scored by hand, against the evaluation code.

The answers per picture and at both false alarm levels were worked out from the boxes
before the matching code was read or run. The answers by size, and which of two marks is
the double, were added by hand afterwards. Never regenerate any of them from the code: a
difference means that one side is wrong.

Boxes are (x1, y1, x2, y2) in pixels: colour 3840x2160, heat 640x512. An answer is
(people found, doubles, near misses, clear false alarms), at overlap 0.25 and at 0.5:

- found: the mark overlaps a person nobody has marked yet by the threshold or more;
- double: it overlaps enough, but the person already has a higher-scored mark;
- near miss: it touches a person, but by less than the threshold;
- clear false alarm: it touches nobody.
"""

import numpy as np
import pytest
from aerial_search.evaluation.detection import (
    IOU_THRESHOLDS,
    GroundTruth,
    Prediction,
    _matches,
    _recall_at_fppi,
    _Scorer,
    evaluate_detections,
    people_found,
)

COLOUR, HEAT = (3840, 2160), (640, 512)

# (what it shows, camera, people, [(mark, score)], answer at 0.25, answer at 0.5)
PICTURES = [
    ("no people, no marks", COLOUR, [], [], (0, 0, 0, 0), (0, 0, 0, 0)),
    (
        "one exact mark, tied at 0.88 with a rock in the fourth picture",
        COLOUR,
        [(1500, 900, 1540, 980)],
        [((1500, 900, 1540, 980), 0.88)],
        (1, 0, 0, 0),
        (1, 0, 0, 0),
    ),
    (
        "two people, no marks",
        HEAT,
        [(100, 300, 110, 320), (400, 310, 410, 330)],
        [],
        (0, 0, 0, 0),
        (0, 0, 0, 0),
    ),
    (
        "no people, three rocks marked",
        COLOUR,
        [],
        [
            ((200, 200, 240, 280), 0.88),
            ((900, 1500, 940, 1580), 0.30),
            ((3000, 700, 3040, 780), 0.12),
        ],
        (0, 0, 0, 3),
        (0, 0, 0, 3),
    ),
    (
        "two marks on one person: exact, and 70/80 = 0.875",
        COLOUR,
        [(2000, 1200, 2040, 1280)],
        [((2000, 1200, 2040, 1280), 0.93), ((2000, 1200, 2040, 1270), 0.90)],
        (1, 1, 0, 0),
        (1, 1, 0, 0),
    ),
    (
        "one mark over two people standing close: 200/440 = 0.45 of each",
        HEAT,
        [(100, 200, 110, 220), (112, 200, 122, 220)],
        [((100, 200, 122, 220), 0.97)],
        (1, 0, 0, 0),
        (0, 0, 1, 0),
    ),
    (
        "just under a quarter: 2450/10000",
        COLOUR,
        [(1000, 500, 1100, 600)],
        [((1000, 500, 1050, 549), 0.75)],
        (0, 0, 1, 0),
        (0, 0, 1, 0),
    ),
    (
        "just over a quarter: 2550/10000",
        COLOUR,
        [(1000, 500, 1100, 600)],
        [((1000, 500, 1050, 551), 0.72)],
        (1, 0, 0, 0),
        (0, 0, 1, 0),
    ),
    (
        "just under a half: 4900/10000",
        COLOUR,
        [(1000, 500, 1100, 600)],
        [((1000, 500, 1100, 549), 0.70)],
        (1, 0, 0, 0),
        (0, 0, 1, 0),
    ),
    (
        "just over a half: 5100/10000",
        COLOUR,
        [(1000, 500, 1100, 600)],
        [((1000, 500, 1100, 551), 0.68)],
        (1, 0, 0, 0),
        (1, 0, 0, 0),
    ),
    (
        "exactly a quarter (100/400) and exactly a half (200/400)",
        HEAT,
        [(300, 200, 320, 220), (400, 200, 420, 220)],
        [((300, 200, 310, 210), 0.66), ((400, 200, 420, 210), 0.64)],
        (2, 0, 0, 0),
        (1, 0, 1, 0),
    ),
    (
        "equal scores on one person: 12/40 = 0.3, and exact",
        HEAT,
        [(250, 100, 270, 140)],
        [((250, 100, 270, 112), 0.60), ((250, 100, 270, 140), 0.60)],
        (1, 1, 0, 0),
        (1, 0, 1, 0),
    ),
    (
        "person cut by the left edge, mark running 10 pixels outside: 30/40 = 0.75",
        COLOUR,
        [(0, 300, 30, 360)],
        [((-10, 300, 30, 360), 0.58)],
        (1, 0, 0, 0),
        (1, 0, 0, 0),
    ),
    (
        "people 4 by 8 pixels, marks 2 off (16/48 = 0.33) and 3 off (8/56 = 0.14)",
        HEAT,
        [(100, 100, 104, 108), (200, 100, 204, 108)],
        [((102, 100, 106, 108), 0.55), ((203, 100, 207, 108), 0.52)],
        (1, 0, 1, 0),
        (0, 0, 2, 0),
    ),
    (
        "two people overlapping: the first mark is on the second person "
        "(38/42 = 0.90, against 22/58 = 0.38), the next on the first (30/50 = 0.6)",
        COLOUR,
        [(800, 800, 840, 880), (820, 800, 860, 880)],
        [((818, 800, 858, 880), 0.50), ((790, 800, 830, 880), 0.48)],
        (2, 0, 0, 0),
        (2, 0, 0, 0),
    ),
    (
        "the surer mark fits worse: 20/50 = 0.4, then 45/50 = 0.9",
        HEAT,
        [(300, 300, 320, 350)],
        [((300, 300, 320, 320), 0.46), ((300, 300, 320, 345), 0.44)],
        (1, 1, 0, 0),
        (1, 0, 1, 0),
    ),
    (
        "no people, eight warm rocks marked",
        HEAT,
        [],
        [
            ((40 + 60 * i, 400, 52 + 60 * i, 424), score)
            for i, score in enumerate((0.42, 0.40, 0.38, 0.36, 0.34, 0.32, 0.28, 0.26))
        ],
        (0, 0, 0, 8),
        (0, 0, 0, 8),
    ),
    (
        "no people, six bushes marked",
        COLOUR,
        [],
        [
            ((300 + 500 * i, 1800, 340 + 500 * i, 1880), score)
            for i, score in enumerate((0.24, 0.22, 0.20, 0.18, 0.16, 0.14))
        ],
        (0, 0, 0, 6),
        (0, 0, 0, 6),
    ),
    (
        "one person, marked with very little confidence",
        COLOUR,
        [(3000, 1500, 3030, 1560)],
        [((3000, 1500, 3030, 1560), 0.10)],
        (1, 0, 0, 0),
        (1, 0, 0, 0),
    ),
    (
        "three people, two marked, and a sure mark on a rock",
        HEAT,
        [(50, 50, 62, 74), (150, 50, 162, 74), (250, 50, 262, 74)],
        [
            ((50, 50, 62, 74), 0.95),
            ((150, 50, 162, 74), 0.27),
            ((500, 400, 512, 424), 0.92),
        ],
        (2, 0, 0, 1),
        (2, 0, 0, 1),
    ),
]

# The whole set: 20 pictures, 23 people, 40 marks. "At 1 false alarm per picture" is the
# lowest score cutoff that leaves at most 20 false alarms; "1 per 10 pictures", at most 2.
# Marks with equal scores are kept or dropped together, as a cutoff cannot part them.
#
# Overlap 0.25, from the surest mark down. Found: 0.97, 0.95, 0.93. Wrong: 0.92, 0.90 (a
# double). At 0.88 a third wrong mark ties with a found person, so the strict cutoff is
# above it: 3 found. The 20th wrong mark is at 0.18 and the 21st at 0.16; by then 16 are
# found (the 17th is at 0.10).
# Overlap 0.5. Wrong: 0.97, 0.92, then 0.90; found before that: 0.95, 0.93, so 2. The 20th
# wrong mark is at 0.28 and the 21st at 0.26; the 11th person is found at 0.27.
PEOPLE = 23
FOUND_AT_1_PER_PICTURE = {0.25: 16, 0.5: 11}
FOUND_AT_1_PER_10_PICTURES = {0.25: 3, 0.5: 2}
# Doubles count as false alarms here. Were they left out, as marks on a person, 17 and 4
# would be found at overlap 0.25, and still 11 and 2 at 0.5.
# People at overlap 0.25 by size, the square root of the box area in pixels: (people, found
# at 1 false alarm per picture). Under 8: picture 14. 8 to 16: pictures 3 and 6. 16 to 32:
# pictures 11, 12, 16 and 20. Over 32: the other ten people.
BY_SIZE = {
    "very_tiny": (2, 1),
    "tiny": (4, 1),
    "small": (7, 6),
    "medium_plus": (10, 8),
}


def _inputs(pictures=PICTURES) -> tuple[list[GroundTruth], list[Prediction]]:
    truths, predictions = [], []
    for name, frame, people, marks, *_ in pictures:
        camera = "rgb" if frame == COLOUR else "thermal"
        truths.append(GroundTruth(name, people, camera, "clip"))
        predictions.append(
            Prediction(name, [box for box, _ in marks], [score for _, score in marks])
        )
    return truths, predictions


def _marks(pictures, overlap: float) -> tuple[np.ndarray, np.ndarray]:
    """The scores of the marks the scorer counts as people found, and as false alarms."""
    truths, predictions = _inputs(pictures)
    scorer = _Scorer(truths, {p.image_id: p for p in predictions})
    matching = scorer.match([t.image_id for t in truths], {"all": (0.0, np.inf)})
    scores, found, _ = _matches(matching, 0, IOU_THRESHOLDS.index(overlap))
    return scores[found], scores[~found]


@pytest.mark.parametrize("picture", PICTURES, ids=[p[0] for p in PICTURES])
def test_each_picture_equals_the_hand_count(picture) -> None:
    for overlap, answer in ((0.25, picture[4]), (0.5, picture[5])):
        found, wrong = _marks([picture], overlap)
        # The scorer has one kind of wrong mark: doubles, near misses and clear ones.
        assert (len(found), len(wrong)) == (answer[0], sum(answer[1:])), overlap


@pytest.mark.parametrize("overlap", [0.25, 0.5])
def test_people_found_at_a_false_alarm_level_equals_the_hand_count(overlap) -> None:
    found, wrong = _marks(PICTURES, overlap)
    recall = _recall_at_fppi(found, wrong, PEOPLE, len(PICTURES))

    assert recall[1.0] * PEOPLE == pytest.approx(FOUND_AT_1_PER_PICTURE[overlap])
    assert recall[0.1] * PEOPLE == pytest.approx(FOUND_AT_1_PER_10_PICTURES[overlap])


def test_the_reported_numbers_equal_the_hand_count() -> None:
    truths, predictions = _inputs()
    report = evaluate_detections(truths, predictions)

    recall = report.overall.recall_at_fppi
    assert report.overall.n_ground_truth == PEOPLE
    assert recall[1.0] == pytest.approx(16 / 23)
    assert recall[0.1] == pytest.approx(3 / 23)
    for size, (people, found) in BY_SIZE.items():
        metrics = report.by_size[size]
        assert metrics.n_ground_truth == people
        assert metrics.recall_at_fppi[1.0] * people == pytest.approx(found), size

    # Who is found, picture by picture: everyone found at 0.25 but the 17th person.
    flags = people_found(truths, predictions, 1.0)
    expected = [p[4][0] for p in PICTURES]
    expected[18] = 0
    assert [int(flags[t.image_id].sum()) for t in truths] == expected


def test_the_surest_mark_on_a_person_is_the_find_and_the_other_the_double() -> None:
    for number, find, double in ((5, 0.93, 0.90), (16, 0.46, 0.44)):
        found, wrong = _marks([PICTURES[number - 1]], 0.25)
        assert (found.tolist(), wrong.tolist()) == ([find], [double])
