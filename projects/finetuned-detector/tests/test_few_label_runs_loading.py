"""Which finished few-label runs a comparison may use (#441)."""

import hashlib
import importlib.util
import json
from pathlib import Path

import pytest

PATH = Path(__file__).parents[3] / "tools/few_label_runs.py"


@pytest.fixture
def tool():
    spec = importlib.util.spec_from_file_location("few_label_runs", PATH)
    assert spec
    assert spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


BOX = {"x_center": 0.2, "y_center": 0.2, "width": 0.2, "height": 0.2}


@pytest.fixture
def saved(tool, tmp_path, monkeypatch):
    """A finished run's folder, and the folder of its lists."""
    row: dict = {"image": "clip/1.jpg", "collection_id": "clip", "camera": "rgb"}
    row |= {"size": [100, 100], "boxes": [BOX]}
    lists, folder = tmp_path / "lists", tmp_path / "runs/a"
    inputs = []
    for name in ("train_draw7", "validation_draw7", "test"):
        path = lists / "rgb/Baker" / f"{name}.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(row) + "\n")
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        inputs.append({"path": f"/gpu/few-labels/rgb/Baker/{name}.jsonl"})
        inputs[-1]["sha256"] = digest
    records = {"validation": [row], "test": [row]}
    monkeypatch.setattr(tool, "load_lists", lambda *_, **__: records)
    folder.mkdir(parents=True)
    marks = {"image": row["image"], "boxes": [[10, 10, 30, 30]], "scores": [0.9]}
    for name in ("validation", "test"):
        lines = json.dumps({"model_id": "m"}) + "\n" + json.dumps(marks) + "\n"
        (folder / f"{name}_predictions.jsonl").write_text(lines)
    config = {"camera": "rgb", "labels": "few", "recipe": {}}
    record = tool.CLEAN | {"config": config, "fold": "Baker", "seed": 7}
    record |= {"model_id": "m", "inputs": inputs, "commit": "c"}
    (folder / "run.json").write_text(json.dumps(record))
    truth = tool.truths([row])
    found = tool.complete_predictions(folder / "test_predictions.jsonl", [row])
    pair = (truth, list(found.values()))
    levels = json.dumps(tool.both_levels(pair, pair))
    (folder / "alert_level_scores.json").write_text(levels)
    return folder, lists, record


@pytest.mark.parametrize("pictures", [30, 60])
def test_a_run_with_fewer_labels_must_have_trained_on_half_a_draw(
    tool, saved, pictures
):
    folder, lists, record = saved
    config = record["config"] | {"labels": "fewer", "images": {"train": pictures}}
    (folder / "run.json").write_text(json.dumps(record | {"config": config}))
    if pictures == 30:
        assert tool.load(folder, lists)[0] == ("rgb", "fewer", "Baker", 7)
        return
    with pytest.raises(SystemExit, match="half a draw"):
        tool.load(folder, lists)


def test_a_finished_run_loads_with_its_scores(tool, saved):
    folder, lists, _ = saved
    key, loaded = tool.load(folder, lists)
    assert key == ("rgb", "few", "Baker", 7)
    assert loaded["scores"]["1.0"]["test_level"]["found"] == 1


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"scratch": True}, "not a clean"),
        ({"dirty": " M x"}, "not a clean"),
        ({"commit_on_main": False}, "not a clean"),
        ({"status": "failed"}, "not a clean"),
        ({"model_id": "other"}, "not made by this run"),
    ],
)
def test_an_unclean_run_or_another_models_marks_are_refused(
    change, message, tool, saved
):
    folder, lists, record = saved
    (folder / "run.json").write_text(json.dumps(record | change))
    with pytest.raises(SystemExit, match=message):
        tool.load(folder, lists)


def test_other_lists_and_changed_scores_are_refused(tool, saved):
    folder, lists, record = saved
    scores = folder / "alert_level_scores.json"
    scores.write_text(scores.read_text().replace('"found": 1', '"found": 2'))
    with pytest.raises(SystemExit, match="saved scores"):
        tool.load(folder, lists)
    record["inputs"][0]["sha256"] = "0"
    (folder / "run.json").write_text(json.dumps(record))
    with pytest.raises(SystemExit, match="read another"):
        tool.load(folder, lists)
