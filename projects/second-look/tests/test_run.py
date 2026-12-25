"""Whole runs on tiny frames: no test label may reach the training."""

import hashlib
import json
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import pytest
import torch
from aerial_search.evaluation.detection import Prediction
from aerial_search.evaluation.predictions import PredictionLog, read_predictions
from PIL import Image
from second_look import crops, experiment
from second_look.recipe import Recipe

FOLD, OTHER = "220109_Baker", "210417_MtErie"
RECIPE = replace(
    Recipe(), steps=4, eval_every=2, batch_size=8, warmup_steps=1, lora_lr=0.01
)


class Bench(NamedTuple):
    detector: Path
    test: Path
    run: Callable[..., Path]


@pytest.fixture
def bench(tmp_path, monkeypatch, record, tiny_tower):
    """A finished detector run on tiny frames, and a function that runs an arm."""
    manifests, raw = tmp_path / "manifests", tmp_path / "raw"
    view = manifests / "folds" / FOLD / "thermal"
    view.mkdir(parents=True)
    rng = np.random.default_rng(0)
    splits = {
        "train_10pct.jsonl": [record(OTHER, f"t{k}", (4 * k, 8)) for k in range(6)],
        "validation.jsonl": [record(OTHER, f"v{k}", (30, 4 * k)) for k in range(3)],
        "test.jsonl": [record(FOLD, f"x{k}", (4 * k, 20)) for k in range(3)],
    }
    detector = tmp_path / "detector"
    detector.mkdir()
    inputs = []
    for (name, rows), file in zip(
        splits.items(), experiment.FILES.values(), strict=True
    ):
        path = view / name
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))
        sha = hashlib.sha256(path.read_bytes()).hexdigest()
        inputs.append({"path": str(path), "sha256": sha})
        log = PredictionLog(detector / file)
        log.bind("m")
        for r in rows:
            image = raw / r["image"]
            image.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(rng.integers(0, 255, (48, 64, 3), dtype="u1")).save(image)
            person = crops.record_boxes(r)[0]
            wrong = [[0, 0, 9, 7], [50, 30, 62, 46], [51, 30, 63, 46]]
            log.append(Prediction(r["image"], [person, *wrong], [0.5, 0.9, 0.3, 0.2]))
    config: dict[str, Any] = {
        "camera": "thermal",
        "fold": FOLD,
        "percent": 10,
        "limit_frames": 0,
    }
    config |= {"box_labelled": True, "recipe": {"val_frames": 100}}
    run: dict[str, Any] = {
        "status": "completed",
        "seed": 7,
        "commit": None,
        "scratch": True,
    }
    run |= {"model_id": "m", "config": config, "inputs": inputs}
    (detector / "run.json").write_text(json.dumps(run))
    monkeypatch.setattr(experiment.models, "load_tower", tiny_tower)

    def go(name: str, arm: str = "lora", **kwargs) -> Path:
        settings: dict[str, Any] = {
            "arm": arm,
            "detector_run": detector,
            "manifests": manifests,
            "data_root": raw,
            "seed": 7,
            "recipe": RECIPE,
            "scratch": True,
            "run_name": name,
            "device": torch.device("cpu"),
            "workers": 0,
            "repo": tmp_path / "repo",
            "argv": ["x"],
        }
        experiment.run_second_look(**(settings | kwargs))
        return tmp_path / "repo/outputs" / f"scratch-{name}"

    return Bench(detector, view / "test.jsonl", go)


def test_test_labels_change_the_score_and_nothing_else(bench):
    before = bench.run("before")
    rows = [json.loads(line) for line in bench.test.read_text().splitlines()]
    for row in rows:
        row["boxes"][0]["x_center"] = 0.85
    bench.test.write_text("".join(json.dumps(r) + "\n" for r in rows))
    record_path = bench.detector / "run.json"
    run = json.loads(record_path.read_text())
    run["inputs"][2]["sha256"] = hashlib.sha256(bench.test.read_bytes()).hexdigest()
    record_path.write_text(json.dumps(run))
    after = bench.run("after")
    for same in ("training.json", "test_predictions.jsonl"):
        assert (before / same).read_bytes() == (after / same).read_bytes()
    moved = "detection_metrics.json"
    assert (before / moved).read_bytes() != (after / moved).read_bytes()


def test_a_run_rescores_the_merged_boxes_and_records_itself(bench):
    out = bench.run("frozen", "frozen")
    run = json.loads((out / "run.json").read_text())
    assert run["status"] == "completed"
    assert run["trained_parameters"] == 9  # one linear layer on 8 features
    assert run["test_crops"] == 9  # 3 of the 4 boxes: two are merged
    history = json.loads((out / "training.json").read_text())
    assert len(history["validation"]) == 2 * len(RECIPE.weights)
    detected = read_predictions(bench.detector / "test_predictions.jsonl")
    for old, new in zip(
        experiment.merged(detected, 0.1),
        read_predictions(out / "test_predictions.jsonl"),
        strict=True,
    ):
        assert old.image_id == new.image_id
        assert np.array_equal(old.boxes, new.boxes)
    # The only mix on offer is the chosen one, and it must reach the test boxes.
    for weight in (0.0, 1.0):
        forced = replace(RECIPE, weights=(weight,))
        out = bench.run(f"mix-{weight}", "frozen", recipe=forced)
        scores = [
            np.array_equal(old.scores, new.scores)
            for old, new in zip(
                experiment.merged(detected, 0.1),
                read_predictions(out / "test_predictions.jsonl"),
                strict=True,
            )
        ]
        assert scores == [weight == 0] * 3
    with pytest.raises(Exception, match="never overwritten"):
        bench.run("frozen", "frozen")


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda r: r.update(seed=8), "seed"),
        (lambda r: r.update(commit="x"), "commit"),
        (lambda r: r.update(scratch=False), "scratch"),
        (lambda r: r.update(status="failed"), "status"),
        (lambda r: r["config"].update(box_labelled=False), "box_labelled"),
        (lambda r: r["inputs"][0].update(sha256="x"), "inputs"),
        (lambda r: r.update(model_id="other"), "not from the detector's model"),
    ],
)
def test_another_detector_run_is_refused(bench, change, message):
    path = bench.detector / "run.json"
    run = json.loads(path.read_text())
    change(run)
    path.write_text(json.dumps(run))
    with pytest.raises(ValueError, match=message):
        bench.run("refused")


def test_a_normal_run_keeps_the_fixed_settings(bench):
    with pytest.raises(ValueError, match="need --scratch"):
        bench.run("normal", scratch=False)
