"""How the training length is picked from the few-label trials (#441)."""

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import pytest

PATH = Path(__file__).parents[3] / "tools/training_length.py"
sys.path.insert(0, str(PATH.parent))  # as when the script is run
spec = importlib.util.spec_from_file_location("training_length", PATH)
assert spec
assert spec.loader
tool = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tool)


def both(erie: float, baker: float) -> dict[str, float]:
    return {"MtErie": erie, "Baker": baker}


def test_a_longer_run_must_gain_more_than_one_person_per_hundred():
    scores = {300: both(40, 50), 1000: both(42, 49), 3000: both(43, 49)}
    assert tool.choose(scores) == 300  # means 45, 45.5 and 46
    scores[3000] = both(44, 49)
    assert tool.choose(scores) == 1000  # 300 is now 1.5 behind


def test_a_missing_trial_gives_no_choice():
    with pytest.raises(ValueError, match="missing"):
        tool.choose({300: both(1, 2), 1000: both(1, 2)})
    with pytest.raises(ValueError, match="missing"):
        tool.choose({300: both(1, 2), 1000: both(1, 2), 3000: {"MtErie": 1}})


def test_people_found_allows_one_false_alarm_per_picture(tmp_path):
    box = {"x_center": 0.2, "y_center": 0.2, "width": 0.2, "height": 0.2}
    rows = [
        {
            "image": f"clip/{k}.jpg",
            "collection_id": "clip",
            "camera": "rgb",
            "size": [100, 100],
            "boxes": [box],
        }
        for k in range(2)
    ]
    path = tmp_path / "rgb/Baker/validation_draw7.jsonl"
    path.parent.mkdir(parents=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    run = {"inputs": [{"path": f"/elsewhere/{path}", "sha256": digest}]}
    run["model_id"] = "m"
    person, wrong = [10, 10, 30, 30], [60, 60, 80, 80]
    marks = [
        ([wrong, wrong, person], [0.9, 0.8, 0.7]),  # found after two false alarms
        ([wrong, person], [0.6, 0.5]),  # found only after a third
    ]
    lines = [json.dumps({"model_id": "m"})] + [
        json.dumps({"image": r["image"], "boxes": b, "scores": s})
        for r, (b, s) in zip(rows, marks, strict=True)
    ]
    (tmp_path / "validation_predictions.jsonl").write_text("\n".join(lines) + "\n")
    assert tool.people_found(tmp_path, run, tmp_path) == 50
    path.write_text(path.read_text() + "\n")
    with pytest.raises(ValueError, match="not the run's"):
        tool.people_found(tmp_path, run, tmp_path)


def test_marks_of_another_model_are_refused(tmp_path):
    path = tmp_path / "rgb/Baker/validation_draw7.jsonl"
    path.parent.mkdir(parents=True)
    path.write_text("")
    digest = hashlib.sha256(b"").hexdigest()
    run = {"inputs": [{"path": str(path), "sha256": digest}], "model_id": "mine"}
    (tmp_path / "validation_predictions.jsonl").write_text('{"model_id": "other"}\n')
    with pytest.raises(ValueError, match="not made by this run"):
        tool.people_found(tmp_path, run, tmp_path)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"seed": 8}, "not a finished"),
        ({"status": "failed"}, "not a finished"),
        ({"dirty": " M x"}, "not a finished"),
        ({"commit": "b"}, "other settings"),
        ({}, "missing: rgb few, rgb every, thermal few, thermal every"),
    ],
)
def test_mixed_or_unfinished_trials_stop_the_script(
    change, message, tmp_path, monkeypatch
):
    monkeypatch.setattr(tool, "people_found", lambda *_: 50.0)
    monkeypatch.setattr(tool, "code_of", lambda commit: commit)
    for number, extra in enumerate(({}, change)):
        run: dict = {"status": "completed", "dirty": "", "seed": 7, "commit": "a"}
        run |= {"fold": ("Baker", "MtErie")[number]}
        recipe = {"steps": 300, "eval_every": 100, "tile_zoom": 1}
        run["config"] = {"camera": "rgb", "labels": "few", "recipe": recipe}
        run["config"]["tiling"] = {}
        (tmp_path / str(number)).mkdir()
        (tmp_path / str(number) / "run.json").write_text(json.dumps(run | extra))
    monkeypatch.setattr("sys.argv", ["training_length", str(tmp_path)])
    with pytest.raises(SystemExit, match=message):
        tool.main()
