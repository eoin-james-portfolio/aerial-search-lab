"""Milestone 5's first fix: which merge is kept, by the rule fixed beforehand (#444)."""

import importlib
from pathlib import Path

import numpy as np
import pytest
from aerial_search.evaluation.detection import GroundTruth, Prediction

TOOLS = Path(__file__).parents[3] / "tools"


@pytest.fixture
def tool(monkeypatch):
    monkeypatch.syspath_prepend(str(TOOLS))
    return importlib.import_module("choose_merge")


def scores(tool, strict, loose):
    """The same score in each of the three draws."""
    return {
        (allowed, place, draw): n
        for allowed, row in ((tool.STRICT, strict), (tool.LOOSE, loose))
        for place, n in zip(tool.PLACES, row, strict=True)
        for draw in (7, 8, 9)
    }


@pytest.mark.parametrize(
    ("strict", "loose", "kept"),
    [
        ([32, 32, 32, 32], [70, 70, 70, 70], True),
        ([31.9, 32, 32, 32], [70, 70, 70, 70], False),  # gains under 2
        ([40, 40, 30, 30], [70, 70, 70, 70], False),  # ahead at two places only
        ([36, 36, 36, 29], [70, 70, 70, 70], True),  # behind at one place
        ([36, 36, 36, 36], [69, 69, 69, 69], True),
        ([36, 36, 36, 36], [69, 69, 69, 68.9], False),  # loses over 1
        ([30.7, 31.1, 33.1, 33.1], [70, 70, 70, 70], True),  # exactly 2, rounded
    ],
)
def test_a_merge_is_kept_only_if_it_meets_every_line(tool, strict, loose, kept):
    now = scores(tool, [30] * 4, [70] * 4)
    table = {tool.NOW: now, "new": scores(tool, strict, loose)}
    assert tool.choose(table) == ("new" if kept else tool.NOW)


def test_the_best_of_the_kept_merges_wins_and_a_better_refused_one_does_not(tool):
    table = {
        tool.NOW: scores(tool, [30] * 4, [70] * 4),
        "good": scores(tool, [33] * 4, [70] * 4),
        "better": scores(tool, [34] * 4, [70] * 4),
        "refused": scores(tool, [39] * 4, [60] * 4),
    }
    assert tool.choose(table) == "better"
    end = tool.report(table).splitlines()[-2:]
    assert end[0] == "Chosen: better"
    assert "mean +4.0, median +4.0, standard deviation 0.0, above 0 in 12" in end[1]


def test_two_merges_level_at_the_strict_line_are_told_apart_at_the_loose_one(tool):
    table = {
        tool.NOW: scores(tool, [30] * 4, [70] * 4),
        "first": scores(tool, [33] * 4, [70] * 4),
        "second": scores(tool, [33] * 4, [71] * 4),
    }
    assert tool.choose(table) == "second"


def test_merging_sets_the_alert_level_again(tool):
    """Ten pictures, one false alarm allowed. A second mark on one person uses it up.

    Without that mark the level can fall, and the unsure person is found too.
    """
    person, inside = [0, 0, 20, 40], [0, 0, 20, 9]
    boxes = [np.array([person], dtype=float) for _ in range(10)]
    pictures = [GroundTruth(f"clip/{k}", b, "rgb", "clip") for k, b in enumerate(boxes)]
    marks = [Prediction(f"clip/{k}", b, np.array([0.9])) for k, b in enumerate(boxes)]
    twice = np.array([person, inside], dtype=float)
    marks[0] = Prediction("clip/0", twice, np.array([0.9, 0.8]))
    away = np.array([person, [300, 300, 320, 340]], dtype=float)
    marks[1] = Prediction("clip/1", away, np.array([0.9, 0.7]))
    marks[2] = Prediction("clip/2", boxes[2], np.array([0.6]))
    now = tool.people_found(pictures, marks, tool.RULES[tool.NOW])
    merged = tool.people_found(pictures, marks, tool.RULES["half of the smaller mark"])
    assert now == {tool.STRICT: pytest.approx(90), tool.LOOSE: pytest.approx(100)}
    assert merged == {tool.STRICT: pytest.approx(100), tool.LOOSE: pytest.approx(100)}


def test_runs_that_are_not_one_detector_are_refused(tool, monkeypatch, tmp_path):
    asked = []

    def refuse(side, runs):
        asked.append((side, runs))
        raise SystemExit("different settings")

    monkeypatch.setattr(tool.compare_detectors, "read", lambda *a: {"runs": a})
    monkeypatch.setattr(tool.compare_detectors, "one_detector", refuse)
    with pytest.raises(SystemExit, match="different settings"):
        tool.read(tmp_path, "rgb", tmp_path / "lists")
    wanted = {"runs": (tmp_path, "rgb", tmp_path / "lists")}
    assert asked == [(str(tmp_path), wanted)]
