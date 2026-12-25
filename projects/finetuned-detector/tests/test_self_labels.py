"""Boxes on the unlabelled training frames and their check (milestone 05, step 2)."""

import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from aerial_search.evaluation import predictions
from finetuned_detector import experiment as be
from finetuned_detector import self_training
from PIL import Image

TOOL = Path(__file__).resolve().parents[3] / "tools" / "self_label_quality.py"
spec = importlib.util.spec_from_file_location("self_label_quality", TOOL)
assert spec
assert spec.loader
quality = importlib.util.module_from_spec(spec)
spec.loader.exec_module(quality)

FOLD, OTHER = "220109_Baker", "210417_MtErie"


def rec(site: str, name: str) -> dict:
    box = {"x_center": 0.5, "y_center": 0.5, "width": 0.25, "height": 0.25}
    return {
        "site_day": site,
        "collection_id": f"{site}_Enterprise_1",
        "camera": "thermal",
        "image": f"{site}_Enterprise_IR_1/{name}.jpg",
        "size": [64, 48],
        "boxes": [box],
    }


def test_a_labelling_run_boxes_only_the_unlabelled_frames_without_their_labels(
    tmp_path, monkeypatch
):
    manifests, raw = tmp_path / "manifests", tmp_path / "raw"
    view = manifests / "folds" / FOLD / "thermal"
    view.mkdir(parents=True)
    full = [rec(OTHER, f"t{k}") for k in range(5)]
    splits = {
        "train_1pct.jsonl": full[:2],
        "train_100pct.jsonl": full,
        "validation.jsonl": [rec(OTHER, f"v{k}") for k in range(3)],
        "test.jsonl": [rec(FOLD, f"x{k}") for k in range(2)],
    }
    for file, records in splits.items():
        (view / file).write_text("".join(json.dumps(r) + "\n" for r in records))
        for r in records:
            path = raw / r["image"]
            path.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(np.full((48, 64, 3), 90, dtype="u1")).save(path)
    build = be.build_model

    def tiny_model(arch, **kwargs):
        kwargs["pretrained"] = False  # no download in tests
        return build(arch, **kwargs)

    seen = []

    class Spy(be.Frames):
        def __init__(self, records, data_root, size):
            seen.append(records)
            super().__init__(records, data_root, size)

    monkeypatch.setattr(be, "build_model", tiny_model)
    monkeypatch.setattr(be, "Frames", Spy)
    recipe = be.BaselineRecipe(
        input="native", steps=2, batch_size=2, eval_every=1, val_frames=2, workers=0
    )

    def run(name: str, flag: bool, box: bool = False) -> tuple[Path, dict]:
        be.run_baseline(
            manifests=manifests,
            data_root=raw,
            fold=FOLD,
            camera="thermal",
            percent=1,
            seed=7,
            recipe=recipe,
            scratch=True,
            run_name=name,
            device=torch.device("cpu"),
            repo=tmp_path / "repo",
            argv=["x"],
            label_unlabelled=flag,
            box_labelled=box,
        )
        directory = tmp_path / "repo" / "outputs" / f"scratch-{name}"
        return directory, json.loads((directory / "run.json").read_text())

    off, plain = run("off", False)
    seen.clear()
    on, labelled = run("on", True)

    assert "label_unlabelled" not in plain["config"]
    assert "unlabelled" not in plain["config"]["images"]
    assert len(plain["inputs"]) == 3
    assert not (off / be.UNLABELLED_PREDICTIONS).exists()
    assert labelled["config"]["images"]["unlabelled"] == 3
    assert "train_100pct.jsonl" in {Path(i["path"]).name for i in labelled["inputs"]}
    assert [(r["image"], r["boxes"]) for r in seen[-1]] == [
        (r["image"], []) for r in full[2:]
    ]

    def written(directory: Path, name: str) -> list[str]:
        return [p.image_id for p in predictions.read_predictions(directory / name)]

    assert written(on, be.UNLABELLED_PREDICTIONS) == [r["image"] for r in full[2:]]
    assert written(on, be.VALIDATION_PREDICTIONS) == [
        splits["validation.jsonl"][k]["image"] for k in (0, 2)
    ]
    name = predictions.PREDICTIONS_FILENAME
    assert (on / name).read_bytes() == (off / name).read_bytes()

    # For the second look: the labelled frames, with no need of the others.
    boxed, record = run("boxed", False, box=True)
    assert record["config"] == {**plain["config"], "box_labelled": True}
    assert record["inputs"] == plain["inputs"]
    assert written(boxed, be.LABELLED_PREDICTIONS) == [r["image"] for r in full[:2]]
    assert (boxed / be.VALIDATION_PREDICTIONS).read_bytes() == (
        on / be.VALIDATION_PREDICTIONS
    ).read_bytes()
    assert not (boxed / be.UNLABELLED_PREDICTIONS).exists()
    assert (boxed / name).read_bytes() == (off / name).read_bytes()

    # The tool needs no test split, and hidden training labels move no cutoff.
    (view / "test.jsonl").unlink()
    monkeypatch.setattr(self_training, "MIN_BOXES", 1)
    result = quality.assess(on, manifests)
    assert result["unlabelled"]["people"] == 3
    text = "".join(json.dumps({**r, "boxes": []}) + "\n" for r in full)
    (view / "train_100pct.jsonl").write_text(text)
    for entry in labelled["inputs"]:
        if entry["path"].endswith("train_100pct.jsonl"):
            entry["sha256"] = hashlib.sha256(text.encode()).hexdigest()
    (on / "run.json").write_text(json.dumps(labelled))
    hidden = quality.assess(on, manifests)
    assert hidden["unlabelled"]["people"] == 0
    assert hidden["cutoff"] == result["cutoff"]


def test_one_person_is_matched_once_and_by_the_higher_score():
    truth = np.array([[0.0, 0.0, 10.0, 10.0]])
    boxes = [[0, 0, 10, 10], [1, 0, 11, 10], [50, 50, 60, 60]]
    person = quality.match_frame(boxes, [0.5, 0.9, 0.99], truth)
    assert person.tolist() == [-1, 0, -1]


def test_the_cutoff_is_the_lowest_with_nine_in_ten_right_and_ties_stay_together():
    scores = np.array([0.9] * 20 + [0.8] * 2 + [0.7] * 3)
    right = np.array([True] * 20 + [False] * 2 + [True] * 3)
    # 0.8 keeps 20 of 22 right; 0.7, lower, keeps 23 of 25.
    assert quality.choose_cutoff(scores, right) == (0.7, True)
    right[-3:] = False
    assert quality.choose_cutoff(scores, right) == (0.8, True)
    # A tied group cannot be split to keep only its right boxes.
    assert quality.choose_cutoff(np.full(30, 0.5), np.arange(30) < 24) == (0.5, False)
    # Unmet: the best share among 20 or more (20 of 25), not the best of all.
    scores, right = np.linspace(1, 0.1, 40), np.zeros(40, dtype=bool)
    right[5:25] = True
    assert quality.choose_cutoff(scores, right) == (scores[24], False)
    with pytest.raises(ValueError, match="need 20"):
        quality.choose_cutoff(scores[:19], right[:19])
