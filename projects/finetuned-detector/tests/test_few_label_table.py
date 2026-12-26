"""Milestone 2's results table, its hardest place and its stop line (#441)."""

import importlib.util
from pathlib import Path

import pytest

TOOLS = Path(__file__).parents[3] / "tools"


@pytest.fixture
def tool(monkeypatch):
    monkeypatch.syspath_prepend(str(TOOLS))
    spec = importlib.util.spec_from_file_location("table", TOOLS / "few_label_table.py")
    assert spec
    assert spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "code_of", lambda commit: commit)
    return module


def score(hits: float, people: int = 1000) -> dict:
    return {
        "people": people,
        "found": hits,
        "found_iou50": hits / 2,
        "by_size": {
            "small": {"people": people // 4, "found": hits / 10},
            "big": {"people": 3 * people // 4, "found": 9 * hits / 10},
        },
        "clips_nobody_found": ["x"],
        "clips_with_people": 2,
        "false_alarms_per_picture": 0.7,
        "false_alarms_per_minute": 210.0,
    }


def run(hits: float) -> dict:  # each budget and cutoff finds a different number
    one = {"test_level": score(hits), "tuning_level": score(hits - 10)}
    tenth = {"test_level": score(hits - 100), "tuning_level": score(hits - 120)}
    recipe = {"steps": 300, "eval_every": 100, "learning_rate": 0.01}
    return {"scores": {"1.0": one, "0.1": tenth}, "recipe": recipe, "commit": "c"}


def all_runs(tool, gap: float = 50) -> dict:
    """Of 1,000 people few labels find 200, 300, 400 and 500, 10 more each repeat."""
    return {
        (camera, labels, place, seed): run(
            200 + 100 * k + 10 * (seed - 7) + gap * (labels == "every")
        )
        for camera in tool.CAMERAS
        for labels in tool.LABELS
        for k, place in enumerate(tool.PLACES)
        for seed in tool.SEEDS
    }


def test_every_figure_comes_from_its_own_score(tool):
    text = tool.report(all_runs(tool))
    main = "36.0 (35.0 to 37.0) | 26.0 (25.0 to 27.0) | 18.0 (17.5 to 18.5) |"
    assert f"| rgb | few | {main}" in text
    assert "| rgb | few | 1.0 | 21.0 | 31.0 | 41.0 | 51.0 |" in text
    assert "| rgb | few | 0.1 | 11.0 | 21.0 | 31.0 | 41.0 |" in text
    fixed = "0.70 | 210 | 4.0 of 8 |"
    assert f"| rgb | few | 1.0 | 35.0 (34.0 to 36.0) | {fixed}" in text
    assert f"| rgb | few | 0.1 | 24.0 (23.0 to 25.0) | {fixed}" in text
    assert "| Camera | Labels | small | big |" in text
    assert "| rgb | few | 14.4 | 43.2 |" in text
    assert "rgb: hardest place MtErie, 21.0" in text


def test_places_count_equally_whatever_their_number_of_people(tool):
    runs = all_runs(tool)
    for seed in tool.SEEDS:
        level = runs["rgb", "few", "MtErie", seed]["scores"]["1.0"]
        level["test_level"] = score(10 * level["test_level"]["found"], people=10_000)
    assert "| rgb | few | 36.0 (35.0 to 37.0) |" in tool.report(runs)


@pytest.mark.parametrize(
    ("gap", "verdict"),
    [
        (50, "+5.00 per 100, there is a gap"),
        (49.6, "+4.96 per 100, below the stop line"),
        (-60, "-6.00 per 100, below the stop line"),
    ],
)
def test_the_stop_line_is_five_per_hundred_unrounded(gap, verdict, tool):
    assert f"thermal: every label finds {verdict}" in tool.report(all_runs(tool, gap))


def test_missing_or_mixed_runs_give_no_table(tool):
    key = ("rgb", "few", "FHL", 8)
    runs = all_runs(tool)
    runs[key]["commit"] = "other"
    with pytest.raises(SystemExit, match="different code"):
        tool.report(runs)
    runs = all_runs(tool)
    runs[key]["recipe"]["steps"] = 1
    with pytest.raises(SystemExit, match="rgb few: runs used different settings"):
        tool.report(runs)
    runs = all_runs(tool)
    for (camera, labels, *_), one in runs.items():
        if (camera, labels) == ("rgb", "every"):
            one["recipe"]["steps"] = 3000  # allowed
    assert tool.report(runs)
    for (camera, labels, *_), one in runs.items():
        if (camera, labels) == ("rgb", "every"):
            one["recipe"]["learning_rate"] = 0.5
    with pytest.raises(SystemExit, match="differ in more than length"):
        tool.report(runs)
    del runs[key]
    with pytest.raises(SystemExit, match="1 runs missing"):
        tool.report(runs)


def test_the_same_run_twice_is_refused(tool, tmp_path, monkeypatch):
    for name in "ab":
        (tmp_path / name).mkdir()
        (tmp_path / name / "run.json").write_text("{}")
    monkeypatch.setattr(tool, "load", lambda *_: (("rgb", "few", "FHL", 7), run(1)))
    monkeypatch.setattr("sys.argv", ["table", str(tmp_path)])
    with pytest.raises(SystemExit, match="repeats"):
        tool.main()
