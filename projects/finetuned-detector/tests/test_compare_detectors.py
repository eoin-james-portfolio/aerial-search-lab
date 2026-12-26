"""The plan's definition of a win, applied to two detectors (#442)."""

import importlib.util
import json
from pathlib import Path

import pytest

TOOLS = Path(__file__).parents[3] / "tools"


@pytest.fixture
def tool(monkeypatch):
    monkeypatch.syspath_prepend(str(TOOLS))
    path = TOOLS / "compare_detectors.py"
    spec = importlib.util.spec_from_file_location("compare", path)
    assert spec
    assert spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "code_of", lambda commit: commit)
    return module


def score(hits: float) -> dict:
    return {
        "people": 1000,
        "found": hits,
        "found_iou50": hits / 2,
        "by_size": {"small": {"people": 1000, "found": hits}},
        "clips_nobody_found": [],
        "clips_with_people": 2,
        "false_alarms_per_picture": 1.0,
        "false_alarms_per_minute": 300.0,
    }


def side(tool, arch: str, gain: dict | None = None, draws=(0, 0, 0)) -> dict:
    """Of 1,000 people 400 are found, plus what each place and each draw gains."""
    runs = {}
    for place in tool.PLACES:
        for seed, extra in zip(tool.SEEDS, draws, strict=True):
            hits = score(400 + (gain or {}).get(place, 0) + extra)
            worse = score(100)  # the other levels must not decide
            levels = {"test_level": hits, "tuning_level": worse}
            tenth = {"test_level": worse, "tuning_level": worse}
            recipe = {"arch": arch, "steps": 300, "tile_zoom": 1, "batch_size": 8}
            scores = {"1.0": levels, "0.1": tenth}
            runs[place, seed] = {"scores": scores, "recipe": recipe, "commit": arch}
    return runs


ALL = {"MtErie": 50, "Carnation": 50, "FHL": 50, "Baker": 50}


@pytest.mark.parametrize(
    ("gain", "draws", "win", "failed"),
    [
        (ALL, (0, 0, 0), True, None),
        (ALL, (0, 0, -1), False, "at least 5 more"),
        ({**ALL, "FHL": -20, "Baker": 150}, (0, 0, 0), True, None),
        ({"MtErie": 150, "Carnation": 150, "FHL": 0}, (0, 0, 0), False, "better at 3"),
        (ALL, (60, 0, -50), False, "ahead in each"),
        (dict.fromkeys(ALL, -50), (0, 0, 0), False, "at least 5 more"),
    ],
)
def test_a_win_needs_all_three(tool, gain, draws, win, failed):
    text = tool.report(side(tool, "small"), side(tool, "dino", gain, draws))
    assert text.endswith("A win" if win else "No win shown")
    missed = [line for line in text.splitlines() if line.startswith("- NOT met")]
    assert bool(missed) != win
    if failed:
        assert failed in missed[0]
        assert len(missed) == 1 or gain["MtErie"] < 0


def test_both_detectors_are_shown_in_order(tool):
    text = tool.report(side(tool, "small"), side(tool, "dino", ALL))
    assert "| before | small | 40.0 (40.0 to 40.0) |" in text
    assert "| after | dino | 45.0 (45.0 to 45.0) |" in text


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda runs: runs.pop(("FHL", 8)), "after: missing"),
        (lambda runs: runs["FHL", 8].update(commit="x"), "after: runs were made with"),
        (lambda runs: runs["FHL", 8]["recipe"].update(steps=1), "different settings"),
        (
            lambda runs: [r["recipe"].update(tile_zoom=2) for r in runs.values()],
            r"did not see the same: \['tile_zoom'\]",
        ),
    ],
)
def test_an_unfair_comparison_is_refused(tool, change, message):
    after = side(tool, "dino", ALL)
    change(after)
    with pytest.raises(SystemExit, match=message):
        tool.report(side(tool, "small"), after)


def test_other_cameras_and_every_label_runs_are_left_out(tool, tmp_path, monkeypatch):
    kinds = [("rgb", "few"), ("rgb", "every"), ("thermal", "few")]
    for camera, labels in kinds:
        folder = tmp_path / f"{camera}-{labels}"
        folder.mkdir()
        config = {"config": {"camera": camera, "labels": labels}}
        (folder / "run.json").write_text(json.dumps(config))
    seen = []
    key = ("rgb", "few", "FHL", 7)
    monkeypatch.setattr(tool, "load", lambda d, _: (key, seen.append(d.name) or {}))
    assert list(tool.read(tmp_path, "rgb", tmp_path)) == [("FHL", 7)]
    assert seen == ["rgb-few"]
