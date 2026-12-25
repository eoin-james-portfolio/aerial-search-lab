"""Milestone 06's merge rules: which boxes count as the same person."""

import importlib.util
from pathlib import Path

import numpy as np

PATH = Path(__file__).parents[3] / "tools/merge_rule.py"
spec = importlib.util.spec_from_file_location("merge_rule", PATH)
assert spec
assert spec.loader
rules = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rules)

BIG, HEAD, BESIDE = [0, 0, 20, 40], [5, 0, 15, 10], [19, 0, 39, 40]


def test_a_box_inside_a_better_one_goes_and_a_neighbour_stays():
    boxes = np.array([HEAD, BESIDE, BIG], dtype=float)  # not in score order
    scores = np.array([0.5, 0.8, 0.9])
    kept, left = rules.by_smaller_box(0.5)(boxes, scores)
    assert kept.tolist() == [BIG, BESIDE]
    assert left.tolist() == [0.9, 0.8]
    kept, _ = rules.by_iou(0.1)(boxes, scores)  # the head's IoU is 0.125
    assert kept.tolist() == [BIG, BESIDE]


def test_a_dropped_box_drops_no_other():
    # The middle box goes to the first; the third overlaps only the middle one.
    boxes = np.array([[0, 0, 10, 10], [4, 0, 14, 10], [8.5, 0, 18.5, 10]])
    kept, _ = rules.by_smaller_box(0.5)(boxes, np.array([0.9, 0.8, 0.7]))
    assert len(kept) == 2


def test_no_boxes():
    for rule in (rules.by_iou(0.1), rules.by_smaller_box(0.5)):
        assert len(rule(np.empty((0, 4)), np.empty(0))[1]) == 0
