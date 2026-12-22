"""A wrong contrast, quarter or cutoff would silently decide #324."""

import hashlib
import json

import numpy as np
import pytest
from aerial_search.evaluation import contrast
from aerial_search.evaluation.detection import (
    GroundTruth,
    Prediction,
    evaluate_detections,
    people_found,
)
from PIL import Image


def one(pixels: np.ndarray, *boxes: tuple[float, ...]) -> float:
    """The contrast of the first box."""
    return contrast.box_contrasts(pixels, np.array(boxes, dtype=float))[0]


def test_the_ring_is_exactly_eight_pixels_wide() -> None:
    # Bright: the ring's outermost border (96 pixels) and 204 of the 448
    # within it, over half of 544. A ring of 7 would hold 204 of 448 and a
    # ring of 9 300 of 648, both under half.
    within = np.zeros((60, 80), dtype=bool)
    within[13:37, 23:45] = True
    bright = np.zeros((60, 80), dtype=bool)
    bright[12:38, 22:46] = ~within[12:38, 22:46]
    within[20:30, 30:38] = False
    bright.flat[np.flatnonzero(within)[:204]] = True
    pixels = np.where(bright, 200, 50)
    pixels[20:30, 30:38] = 80
    pixels[20:25, 30:38] = 100  # mean inside 90, darker than the ring
    assert one(pixels, (30, 20, 38, 30)) == -110


def test_a_neighbour_in_the_ring_is_not_ground() -> None:
    pixels = np.full((60, 80), 50)
    pixels[20:30, 30:36] = 100
    pixels[:, 37:] = pixels[:, :29] = 250
    # The left box covers its last pixel column only in part.
    right, left = (37, 0, 80, 60), (0, 0, 28.1, 60)
    assert one(pixels, (30, 20, 36, 30), right, left) == 50
    assert one(pixels, (30, 20, 36, 30)) == -150


@pytest.mark.parametrize("box", [(0, 0, 6, 10), (74, 50, 80, 60)])
def test_the_ring_is_cut_at_the_image_edge(box: tuple[int, ...]) -> None:
    pixels = np.full((60, 80), 255)  # would count if the ring wrapped round
    x1, y1, x2, y2 = box
    pixels[max(0, y1 - 8) : y2 + 8, max(0, x1 - 8) : x2 + 8] = 50
    pixels[y1:y2, x1:x2] = 120
    assert one(pixels, box) == 70


def test_a_box_smaller_than_a_pixel_reads_the_pixel_under_its_centre() -> None:
    pixels = np.full((60, 80), 50)
    pixels[20, 10] = 90
    assert one(pixels, (10.6, 20.6, 10.9, 20.9)) == 40


def test_a_person_with_no_ground_around_them_is_in_neither_quarter() -> None:
    covered = np.array([[0.0, 0, 4, 4], [0, 0, 20, 20]])
    values = contrast.box_contrasts(np.zeros((20, 20)), covered)
    assert np.isnan(values).all()
    faint, bright = contrast.quarters(np.array([1.0, 2, 3, 4, np.nan]))
    assert (faint.nonzero()[0].tolist(), bright.nonzero()[0].tolist()) == ([0], [3])


def test_people_tied_at_the_edge_of_a_quarter_all_join_it() -> None:
    values = np.array([2.0, 9, 1, 2, 6, 5, 9, 2])
    faint, bright = contrast.quarters(values)
    assert sorted(values[faint]) == [1, 2, 2, 2]
    assert sorted(values[bright]) == [9, 9]
    with pytest.raises(ValueError, match="too many ties"):
        contrast.quarters(np.full(8, 4.0))


@pytest.mark.parametrize("seed", range(8))
def test_everyone_found_is_the_scorers_own_recall(seed: int) -> None:
    rng = np.random.default_rng(seed)  # crowded frames, many tied scores
    truths, found = [], []
    for i in range(12):
        corner = rng.uniform(0, 60, (int(rng.integers(0, 6)), 2))
        boxes = np.hstack([corner, corner + rng.uniform(10, 40, corner.shape)])
        truths.append(GroundTruth(str(i), boxes, "thermal", "f"))
        noise = rng.uniform(0, 60, (int(rng.integers(0, 4)), 2))
        near = boxes + rng.uniform(-4, 4, boxes.shape)
        guesses = np.vstack([near, np.hstack([noise, noise + 15])])
        scores = rng.integers(1, 12, len(guesses)) / 12
        found.append(Prediction(str(i), guesses, scores))
    recall = evaluate_detections(truths, found).overall.recall_at_fppi
    for fppi, expected in recall.items():
        flags = np.concatenate(list(people_found(truths, found, fppi).values()))
        assert flags.mean() == pytest.approx(expected)


def test_a_run_reports_the_recall_and_count_of_each_quarter(tmp_path) -> None:
    # One frame: a tiny person and eight of 20 px, brighter from left to right.
    # All but the tiny one and the two faintest are found.
    pixels = np.full((100, 400), 50, dtype=np.uint8)
    boxes, people = [], [(380, 4, 250), *((40 * i, 20, 60 + 10 * i) for i in range(8))]
    for x, side, value in people:
        pixels[40 : 40 + side, x : x + side] = value
        centre = {"x_center": (x + side / 2) / 400, "y_center": (40 + side / 2) / 100}
        boxes.append({**centre, "width": side / 400, "height": side / 100})
    Image.fromarray(pixels).save(tmp_path / "a.png")
    frame = {"image": "a.png", "size": [400, 100], "boxes": boxes}
    line = json.dumps({**frame, "camera": "thermal", "collection_id": "f"}) + "\n"
    (tmp_path / "test.jsonl").write_text(line)
    found = [[x, 40, x + 20, 60] for x, _, _ in people[3:]]
    line = json.dumps({"image": "a.png", "boxes": found, "scores": [0.9] * 6}) + "\n"
    (tmp_path / "test_predictions.jsonl").write_text(line)
    digest = hashlib.sha256((tmp_path / "test.jsonl").read_bytes()).hexdigest()
    inputs = [{"path": str(tmp_path / "test.jsonl"), "sha256": digest}]
    run = {"status": "completed", "scratch": False, "fold": "s", "seed": 7}
    (tmp_path / "run.json").write_text(
        json.dumps({**run, "config": {}, "inputs": inputs})
    )
    result = contrast.quarter_recall(tmp_path, tmp_path)
    assert (result["faint"], result["n_faint"]) == (0.0, 2)
    assert (result["bright"], result["n_bright"]) == (1.0, 2)
    assert result["everyone"] == pytest.approx(6 / 9)


def test_a_gap_between_flights_disappears_inside_them() -> None:
    # Flight a is faint and never found, b bright and always found: contrast
    # looks decisive overall, and explains nothing inside either flight.
    contrasts = np.arange(80.0)
    found = contrasts >= 40
    strata = np.array(["a"] * 40 + ["b"] * 40)
    low, high = contrast.quarters(contrasts)
    assert (found[low].mean(), found[high].mean()) == (0.0, 1.0)
    assert contrast.stratified_recall(contrasts, found, strata) == (0.5, 0.5, 80)


def test_expected_recall_reweights_the_source_to_the_targets_mix() -> None:
    cells = np.repeat([1, 2, 3], [20, 20, 5])
    found = np.concatenate([np.zeros(20), np.ones(20), np.ones(5)]).astype(bool)
    value, covered = contrast.expected_recall((cells, found), np.array([1, 1, 1, 2, 3]))
    assert value == 0.25  # cell 3 has too few source people to count
    assert covered.tolist() == [True, True, True, True, False]


def test_ratio_interval_treats_a_block_as_one_case() -> None:
    faint = np.tile([True, True, False, False], 25)
    found = np.tile([0.0, 1.0, 1.0, 1.0], 25)
    # Every block alike: no uncertainty, whatever is drawn.
    same = contrast.ratio_interval(faint, ~faint, found, np.repeat(np.arange(25), 4))
    assert same == (0.5, 0.5)
    # Four unlike blocks of 25 people are far less certain than 100 cases.
    mixed = np.where(faint, np.repeat([0.0, 0.0, 1.0, 1.0], 25), 1.0)
    low, high = contrast.ratio_interval(
        faint, ~faint, mixed, np.repeat(np.arange(4), 25)
    )
    assert low < 0.1
    assert high > 0.9
