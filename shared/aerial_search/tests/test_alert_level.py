"""Scores at a fixed alert level, against counts made by hand."""

import math

import numpy as np
import pytest
from aerial_search.evaluation.alert_level import alert_level, both_levels, scores_at
from aerial_search.evaluation.detection import (
    GroundTruth,
    Prediction,
    evaluate_detections,
)

A, B, C = (0, 0, 10, 10), (100, 0, 140, 40), (300, 300, 306, 306)
FAR = (500, 500, 510, 510)
LOOSE = (0, 0, 10, 25)  # overlaps A by 0.4: found at 0.25 and not at 0.5


def picture(name, clip, people, marks):
    return (
        GroundTruth(name, people, "rgb", clip),
        Prediction(name, [b for b, _ in marks], [s for _, s in marks]),
    )


def split(pictures):
    return [t for t, _ in pictures], [p for _, p in pictures]


# Marks by score: 0.9 finds B, 0.8 false, 0.7 finds A loosely, 0.6 a second mark on B
# (false), 0.5 false, 0.4 finds C.
TEST = split(
    [
        picture("1", "one", [A, B], [(B, 0.9), (LOOSE, 0.7), (B, 0.6)]),
        picture("2", "one", [], [(FAR, 0.8)]),
        picture("3", "two", [C], [(FAR, 0.5), (C, 0.4)]),
        picture("4", "empty", [], []),
    ]
)


def test_the_counts_at_a_level_equal_the_hand_count() -> None:
    got = scores_at(*TEST, 0.6)
    assert (got["people"], got["found"], got["found_iou50"]) == (3, 2, 1)
    assert got["false_alarms"] == 2  # 0.8, and the second mark on B
    assert got["false_alarms_per_picture"] == 0.5
    assert got["false_alarms_per_minute"] == pytest.approx(150)  # five a second
    assert got["by_size"]["very_tiny"] == {"people": 1, "found": 0}
    assert got["by_size"]["tiny"] == {"people": 1, "found": 1}
    assert got["by_size"]["medium_plus"] == {"people": 1, "found": 1}
    # The clip without people is no clip where somebody was missed.
    assert (got["clips_with_people"], got["clips_nobody_found"]) == (2, ["two"])
    assert scores_at(*TEST, 0.4)["clips_nobody_found"] == []


def test_a_faster_flight_is_less_footage() -> None:
    marks = [(FAR, 0.9)]
    fast = [picture(str(n), "200910_Carnation_FLIR_IR_3", [], marks) for n in range(72)]
    slow = [picture(f"s{n}", "210529_Carnation_x", [], marks) for n in range(50)]
    # 72 pictures at 7.2 a second and 50 at 5 a second are ten seconds each.
    for pictures, alarms, seconds in ((fast, 72, 10), (slow, 50, 10)):
        got = scores_at(*split(pictures), 0.5)["false_alarms_per_minute"]
        assert got == pytest.approx(alarms * 60 / seconds)
    both = scores_at(*split(fast + slow), 0.5)["false_alarms_per_minute"]
    assert both == pytest.approx(122 * 60 / 20)


def test_overlap_of_exactly_a_half_at_exactly_the_level_counts() -> None:
    half = (0, 0, 10, 20)  # overlaps A by 0.5
    got = scores_at(*split([picture("1", "one", [A], [(half, 0.5)])]), 0.5)
    assert (got["found"], got["found_iou50"]) == (1, 1)


def test_a_person_is_counted_in_their_own_size_whatever_the_order() -> None:
    # The scorer sorts people by position; B is the larger, and only B is found.
    for people in ([A, B], [B, A]):
        got = scores_at(*split([picture("1", "one", people, [(B, 0.9)])]), 0.5)
        assert got["by_size"]["medium_plus"] == {"people": 1, "found": 1}
        assert got["by_size"]["tiny"] == {"people": 1, "found": 0}


@pytest.mark.parametrize(
    ("budget", "level"), [(0, 0.9), (0.25, 0.7), (0.5, 0.6), (0.74, 0.6), (0.75, 0.4)]
)
def test_the_level_is_the_lowest_score_within_the_budget(budget, level) -> None:
    assert alert_level(*TEST, budget) == level


def test_a_mark_and_a_false_alarm_with_the_same_score_are_kept_or_dropped_together():
    tied = split([picture("1", "one", [A], [(A, 0.5), (FAR, 0.5)])])
    assert alert_level(*tied, 0.5) == math.inf
    nothing = scores_at(*tied, math.inf)
    assert (nothing["level"], nothing["found"], nothing["false_alarms"]) == (None, 0, 0)


def test_the_level_of_the_tuning_pictures_is_applied_to_the_test_pictures() -> None:
    tuning = split([picture("t", "tuning", [A], [(A, 0.95), (FAR, 0.65), (FAR, 0.3)])])
    got = both_levels(tuning, TEST)["1.0"]
    assert got["tuning_level"]["level"] == 0.65
    assert (got["tuning_level"]["found"], got["tuning_level"]["false_alarms"]) == (2, 1)
    assert (got["test_level"]["level"], got["test_level"]["found"]) == (0.4, 3)


def test_the_test_level_gives_the_people_found_of_the_main_score() -> None:
    rng = np.random.default_rng(0)
    for _ in range(50):
        pictures = []
        for n in range(12):
            corner = rng.integers(0, 60, (int(rng.integers(0, 4)), 2))
            people = np.hstack([corner, corner + rng.integers(4, 40, (len(corner), 2))])
            marks = [
                (
                    np.r_[b[:2] + rng.integers(-6, 7, 2), b[2:] + 7],
                    rng.integers(1, 9) / 9,
                )
                for b in [*people, *people, np.array((70, 70, 80, 80))]
                if rng.random() < 0.6
            ]
            pictures.append(picture(str(n), f"clip {n % 3}", people, marks))
        truths, predictions = split(pictures)
        report = evaluate_detections(truths, predictions).overall
        for budget in (0.1, 1.0):
            got = scores_at(
                truths, predictions, alert_level(truths, predictions, budget)
            )
            assert got["found"] / got["people"] == report.recall_at_fppi[budget]
            assert got["false_alarms_per_picture"] <= budget
            for part in ("by_size", "by_clip"):
                parts = got[part].values()
                assert sum(p["found"] for p in parts) == got["found"]
                assert sum(p["people"] for p in parts) == got["people"]


def test_predictions_that_miss_a_picture_are_refused() -> None:
    truths, predictions = TEST
    for wrong in (predictions[1:], [*predictions, predictions[0]]):
        with pytest.raises(ValueError, match=r"cover exactly|more than once"):
            alert_level(truths, wrong, 1.0)
        with pytest.raises(ValueError, match=r"cover exactly|more than once"):
            scores_at(truths, wrong, 0.5)
