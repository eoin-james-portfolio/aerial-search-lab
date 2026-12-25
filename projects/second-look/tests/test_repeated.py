"""The most repeated wrong objects, which must not pass the trial alone."""

import numpy as np
from aerial_search.evaluation.detection import Prediction
from second_look import repeated

PERSON = [90.0, 90, 110, 110]


def frame(number: int, clip: str = "1") -> dict:
    box = {"x_center": 0.5, "y_center": 0.5, "width": 0.1, "height": 0.1}
    return {
        "collection_id": clip,
        "frame": number,
        "image": f"{clip}/{number}.jpg",
        "size": [200, 200],
        "boxes": [box],
    }


def test_the_longest_tracks_follow_overlap_over_short_gaps_in_one_clip():
    records = [frame(k) for k in range(20)] + [frame(20, "2")]
    none = (np.empty((0, 4)), np.empty(0))

    def at(x: float, score: float = 0.9):
        return np.array([[x, 0, x + 10, 10]]), np.array([score])

    def alarms(places: dict):
        return [places.get(k, none) for k in range(len(records))]

    # It moves 3 px a frame. One seed sees part of it, another the rest; frames
    # 3 to 7 have none. Frame 14 is one too far, and frame 20 is another clip.
    first = alarms({0: at(0), 1: at(3), 2: at(6), 20: at(9)})
    both = np.array([[6.5, 0, 16.5, 10], [100, 0, 110, 10]]), np.array([0.8, 0.7])
    second = alarms({2: both, 8: at(9), 15: at(9), 5: at(100)})
    tracks = repeated.most_repeated(records, [first, second])
    frames = [[r["frame"] for r, _ in track] for track in tracks]
    assert frames == [[0, 1, 2, 8], [2, 5], [15]]  # the longest three of four
    assert [box[0] for _, box in tracks[0]] == [0, 3, 6, 9]

    # Frame 2 is in two tracks.
    boxes = [[7, 0, 17, 10], [50, 0, 60, 10], [101, 0, 111, 10]]
    p = Prediction(records[2]["image"], boxes, [0.9, 0.8, 0.7])
    elsewhere = Prediction(records[4]["image"], [[4, 0, 14, 10]], [0.9])
    left = repeated.without([p, elsewhere], tracks)
    assert np.asarray(left[0].boxes).tolist() == [[50, 0, 60, 10]]
    assert left[1] is elsewhere


def test_confident_false_alarms_stop_at_the_budget_and_ties_go_together():
    records = [frame(k) for k in range(20)]
    scores = [0.9, 0.8, 0.7, 0.6]

    def found(scores):
        rows = [Prediction(r["image"], [PERSON], [0.95]) for r in records]
        for k, s in enumerate(scores):
            boxes = [PERSON, [0, 0, 9, 9]]
            rows[k] = Prediction(records[k]["image"], boxes, [0.95, s])
        return rows

    def kept(scores):
        frames = repeated.confident_false_alarms(records, found(scores))
        return [float(s) for _, kept_scores in frames for s in kept_scores]

    assert kept(scores) == [0.9, 0.8]
    assert kept([0.9, 0.8, 0.8]) == [0.9]
    assert kept([0.9]) == [0.9]
