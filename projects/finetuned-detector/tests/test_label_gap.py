"""Milestone 2's stop line with half of each few-label draw (#441)."""

import importlib.util
import json
from pathlib import Path

import pytest

TOOLS = Path(__file__).parents[3] / "tools"


@pytest.fixture
def tool(monkeypatch):
    monkeypatch.syspath_prepend(str(TOOLS))
    spec = importlib.util.spec_from_file_location("gap", TOOLS / "label_gap.py")
    assert spec
    assert spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "code_of", lambda commit: commit)
    return module


def run(hits: float, steps: int, commit: str) -> dict:
    score = {
        "people": 1000,
        "found": hits,
        "found_iou50": hits,
        "by_size": {"all": {"people": 1000, "found": hits}},
        "clips_nobody_found": [],
        "clips_with_people": 1,
        "false_alarms_per_picture": 1.0,
        "false_alarms_per_minute": 300.0,
    }
    both = {"test_level": score, "tuning_level": score}
    recipe = {"steps": steps, "eval_every": 100}
    scores = {"1.0": both, "0.1": both}
    return {"scores": scores, "recipe": recipe, "commit": commit}


def groups(tool, **found: float) -> dict:
    """People found of 1,000 by each group; each repeat finds 10 more."""
    kinds = {
        "few": (500, 300, "a"),
        "every": (550, 1000, "a"),
        "longer": (600, 3000, "b"),
        "fewer": (480, 300, "c"),
    }
    return {
        name: {
            (place, seed): run(found.get(name, hits) + 10 * (seed - 7), steps, commit)
            for place in tool.PLACES
            for seed in tool.SEEDS
        }
        for name, (hits, steps, commit) in kinds.items()
    }


@pytest.mark.parametrize(
    ("fewer", "verdict"),
    [
        (500, "+5.000 against 5, the camera stays"),
        (500.04, "+4.996 against 5, the camera leaves"),
        (700, "-15.000 against 5, the camera leaves"),
    ],
)
def test_the_main_runs_with_every_label_decide(fewer, verdict, tool):
    text = tool.report("rgb", groups(tool, fewer=fewer))
    assert f"Stop line: {verdict}" in text


def test_every_gap_names_its_own_runs(tool):
    text = tool.report("rgb", groups(tool))
    for line in (
        "every label less 30 pictures: 7.0",
        "every label, 3000 steps less 30 pictures: 12.0",
        "every label less 60 pictures: 5.0",
        "every label, 3000 steps less 60 pictures: 10.0",
    ):
        assert line in text


def test_mismatched_runs_give_no_verdict(tool):
    key = ("FHL", 8)
    for name, field, value, message in (
        ("fewer", "commit", "z", "different code"),
        ("fewer", "weights", "other", "different settings"),
        ("fewer", "tiling", "other", "different settings"),
        ("fewer", "studied", "other", "different settings"),
    ):
        mine = groups(tool)
        mine[name][key][field] = value
        with pytest.raises(SystemExit, match=message):
            tool.report("rgb", mine)
    for name, field, value, message in (
        ("fewer", "steps", 1000, "more than the labels"),
        ("every", "learning_rate", 0.5, "more than the length"),
        ("fewer", "optimiser", "adamw", "more than the labels"),
        ("longer", "steps", 1000, "longer runs are not 3000 steps"),
        ("every", "steps", 3000, "every runs are not 1000 steps"),
    ):
        mine = groups(tool)
        for one in mine[name].values():
            one["recipe"][field] = value
        with pytest.raises(SystemExit, match=message):
            tool.report("rgb", mine)
    mine = groups(tool)
    del mine["fewer"][key]
    with pytest.raises(SystemExit, match="fewer: 1 runs missing"):
        tool.report("rgb", mine)


def test_an_option_added_after_the_main_runs_changes_nothing(tool):
    mine = groups(tool)
    for one in mine["fewer"].values():
        one["recipe"] |= {"optimiser": "sgd", "backbone_learning_rate": None}
    assert tool.report("rgb", mine)


def test_each_group_comes_from_its_own_folder_camera_and_labels(
    tool, tmp_path, monkeypatch
):
    for folder in ("main", "longer", "fewer"):
        for camera in ("rgb", "thermal"):
            for labels in ("few", "every", "fewer"):
                path = tmp_path / folder / f"{camera}-{labels}"
                path.mkdir(parents=True)
                config = {"config": {"camera": camera, "labels": labels}}
                (path / "run.json").write_text(json.dumps(config))
    monkeypatch.setattr(
        tool,
        "load",
        lambda path, _: (
            ("", "", "FHL", 7),
            {"from": f"{path.parent.name}/{path.name}"},
        ),
    )
    folders = [tmp_path / name for name in ("main", "longer", "fewer")]
    found = tool.collect("rgb", *folders, tmp_path)
    assert {name: runs["FHL", 7]["from"] for name, runs in found.items()} == {
        "few": "main/rgb-few",
        "every": "main/rgb-every",
        "longer": "longer/rgb-every",
        "fewer": "fewer/rgb-fewer",
    }
    with pytest.raises(SystemExit, match="repeats every, FHL, draw 7"):
        tool.read(tmp_path, "rgb", "every", tmp_path)
