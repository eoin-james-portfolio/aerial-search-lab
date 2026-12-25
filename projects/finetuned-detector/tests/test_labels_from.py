"""`train-baseline --labels-from`: a labeller run's boxes in a student run."""

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from aerial_search.evaluation import predictions
from aerial_search.evaluation.detection import Prediction
from finetuned_detector import experiment as be
from finetuned_detector import self_training
from PIL import Image

FOLD, OTHER = "220109_Baker", "210417_MtErie"
BOX = np.array([[24.0, 18.0, 40.0, 30.0]])  # `rec`'s box, in pixels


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


def predicted(path: Path, model_id: str, frames: list[dict]) -> None:
    path.unlink()
    log = predictions.PredictionLog(path)
    log.bind(model_id)
    for r in frames:
        log.append(Prediction(r["image"], BOX, np.array([0.9])))


def test_a_student_learns_from_the_labeller_and_never_from_hidden_labels(
    tmp_path, monkeypatch
):
    manifests, raw = tmp_path / "manifests", tmp_path / "raw"
    view = manifests / "folds" / FOLD / "thermal"
    view.mkdir(parents=True)
    full = [rec(OTHER, f"t{k}") for k in range(5)]
    splits = {
        "train_1pct.jsonl": full[:2],
        "train_100pct.jsonl": full,
        "validation.jsonl": [rec(OTHER, f"v{k}") for k in range(2)],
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

    monkeypatch.setattr(be, "build_model", tiny_model)
    monkeypatch.setattr(self_training, "MIN_BOXES", 1)
    recipe = be.BaselineRecipe(
        input="tiled", steps=3, batch_size=2, eval_every=3, val_frames=2, workers=0
    )

    def run(name: str, **kwargs: Any) -> Path:
        options: dict[str, Any] = {"seed": 7, "recipe": recipe, **kwargs}
        be.run_baseline(
            manifests=manifests,
            data_root=raw,
            fold=FOLD,
            camera="thermal",
            percent=1,
            scratch=True,
            run_name=name,
            device=torch.device("cpu"),
            repo=tmp_path / "repo",
            argv=["x"],
            **options,
        )
        return tmp_path / "repo" / "outputs" / f"scratch-{name}"

    labeller = run("labeller", label_unlabelled=True)
    made = json.loads((labeller / "run.json").read_text())
    unlabelled = labeller / be.UNLABELLED_PREDICTIONS
    predicted(unlabelled, made["model_id"], full[2:])
    validation = labeller / be.VALIDATION_PREDICTIONS
    predicted(validation, made["model_id"], splits["validation.jsonl"])

    student = run("student", labels_from=labeller)
    used = json.loads((student / "run.json").read_text())
    history = json.loads((student / "training.json").read_text())
    assert used["self_labels"] == history["self_labels"]
    assert used["self_labels"] == {
        "labeller": str(labeller),
        "predictions_sha256": hashlib.sha256(unlabelled.read_bytes()).hexdigest(),
        "validation_predictions_sha256": hashlib.sha256(
            validation.read_bytes()
        ).hexdigest(),
        "cutoff": 0.9,
        "target_met": True,
        "kept": 3,
        "doubtful": 0,
        "demoted": 0,
        "tiles": 3,
    }
    assert history["train_boxes"] == 2  # the labelled frames' alone

    small = run("small", labels_from=labeller, small_unknown=True)
    assert json.loads((small / "run.json").read_text())["config"]["small_unknown"]
    assert "small_unknown" not in used["config"]
    assert json.loads((small / "training.json").read_text())["loss"] != history["loss"]

    # Interrupted after two steps and resumed: the same losses.
    loss, calls = be.total_loss, []

    def stop_at_third(*args):
        calls.append(1)
        if len(calls) == 3:
            raise KeyboardInterrupt
        return loss(*args)

    again: dict[str, Any] = {
        "labels_from": labeller,
        "checkpoint_dir": tmp_path / "checkpoints",
    }
    again["checkpoint_every"] = 1
    with monkeypatch.context() as patch:
        patch.setattr(be, "total_loss", stop_at_third)
        with pytest.raises(KeyboardInterrupt):
            run("stopped", **again)
    resumed = run("resumed", **again)
    assert (
        json.loads((resumed / "training.json").read_text())["loss"] == history["loss"]
    )

    # Other hidden labels (the frames outside the 1%): the same training.
    hidden = full[:2] + [{**r, "boxes": []} for r in full[2:]]
    text = "".join(json.dumps(r) + "\n" for r in hidden)
    (view / "train_100pct.jsonl").write_text(text)
    for entry in made["inputs"]:
        if entry["path"].endswith("train_100pct.jsonl"):
            entry["sha256"] = hashlib.sha256(text.encode()).hexdigest()
    (labeller / "run.json").write_text(json.dumps(made))
    blind = run("blind", labels_from=labeller)
    assert json.loads((blind / "training.json").read_text())["loss"] == history["loss"]

    def refused(match: str, **kwargs):
        with pytest.raises(ValueError, match=match):
            run("refused", **{"labels_from": labeller, **kwargs})
        assert not (tmp_path / "repo" / "outputs" / "scratch-refused").exists()

    refused("seed", seed=8)
    refused("needs labels_from", labels_from=None, small_unknown=True)
    refused("tiling", recipe=be.replace(recipe, tile_zoom=2))
    refused("tiled", recipe=be.replace(recipe, input="native"))
    changes = {"commit": "0" * 40, "status": "failed", "inputs": made["inputs"][:-1]}
    for key, value in changes.items():
        (labeller / "run.json").write_text(json.dumps({**made, key: value}))
        refused(key)
    (labeller / "run.json").write_text(json.dumps(made))
    for frame in (splits["test.jsonl"][0], splits["validation.jsonl"][0]):
        predicted(unlabelled, made["model_id"], [*full[2:], frame])
        refused("1 not in")
    predicted(unlabelled, "other", full[2:])
    refused("model")
