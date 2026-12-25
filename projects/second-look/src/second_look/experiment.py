"""One arm of the second look: train on a detector run's boxes, score its test boxes.

The boxes never change, only their scores. Training and selection read the
labelled training frames and the validation frames. The test frames reach the
model without their labels, once, after the step and the mix are chosen; their
labels are read only to score the finished predictions file.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from aerial_search import run as run_module
from aerial_search import runner
from aerial_search.data.records import select_records, subsample
from aerial_search.data.tiling import merge_detections
from aerial_search.evaluation.predictions import (
    PREDICTIONS_FILENAME,
    Prediction,
    PredictionLog,
    complete_predictions,
    read_model_id,
    score_file,
)
from finetuned_detector.checkpoints import weights_id
from finetuned_detector.experiment import use_deterministic_gpu
from finetuned_detector.self_training import (
    LABELLED_PREDICTIONS,
    VALIDATION_PREDICTIONS,
)

from second_look import crops as cropping
from second_look import model as models
from second_look.recipe import Recipe
from second_look.training import boxes_of, fit, look, mix

WEIGHTS = "second_look.pt"
FILES = {
    "train": LABELLED_PREDICTIONS,
    "validation": VALIDATION_PREDICTIONS,
    "test": PREDICTIONS_FILENAME,
}


@dataclass(frozen=True)
class DetectorRun:
    """A finished `train-baseline --box-labelled` run and its boxes as saved."""

    config: dict[str, Any]
    model_id: str
    paths: dict[str, Path]  # the manifests
    records: dict[str, list[dict]]
    boxes: dict[str, list[Prediction]]  # one per record


def read_detector(
    run_dir: Path, manifests: Path, seed: int, commit: str | None, scratch: bool
) -> DetectorRun:
    """The run, refused unless it is complete, has this run's seed, commit and
    manifests, and all three of its files hold its own model's boxes."""
    run = json.loads((run_dir / "run.json").read_text())
    config = run["config"]
    paths, records = select_records(
        manifests, config["fold"], config["camera"], config["percent"]
    )
    mine = {
        "status": "completed",
        "seed": seed,
        "commit": commit,
        "scratch": scratch,
        "box_labelled": True,
        "inputs": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths.values()
        },
    }
    theirs = {key: run.get(key) for key in ("status", "seed", "commit", "scratch")}
    theirs["box_labelled"] = config.get("box_labelled")
    theirs["inputs"] = {Path(i["path"]).name: i["sha256"] for i in run["inputs"]}
    differ = sorted(key for key in mine if theirs[key] != mine[key])
    if differ or not run.get("model_id"):
        raise ValueError(f"{run_dir} cannot be looked at again: {differ} differ")
    limit = config["limit_frames"]
    records = {role: subsample(rows, limit) for role, rows in records.items()}
    records["validation"] = subsample(
        records["validation"], config["recipe"]["val_frames"]
    )
    boxes = {}
    for role, name in FILES.items():
        if read_model_id(run_dir / name) != run["model_id"]:
            raise ValueError(f"{run_dir / name} is not from the detector's model")
        found = complete_predictions(run_dir / name, records[role])
        boxes[role] = [found[str(r["image"])] for r in records[role]]
    return DetectorRun(config, run["model_id"], paths, records, boxes)


def merged(predictions: Sequence[Prediction], iou: float) -> list[Prediction]:
    return [
        Prediction(
            p.image_id,
            *merge_detections(np.asarray(p.boxes), np.asarray(p.scores), iou),
        )
        for p in predictions
    ]


def run_second_look(
    *,
    arm: str,
    detector_run: Path,
    manifests: Path,
    data_root: Path,
    seed: int,
    recipe: Recipe,
    scratch: bool,
    run_name: str | None,
    device: torch.device,
    workers: int = 2,
    repo: Path | None = None,
    argv: list[str] | None = None,
) -> dict[str, Any]:
    """One run. It cannot be resumed: an existing run directory is refused."""
    if not scratch and (recipe != Recipe() or device.type not in ("cpu", "cuda")):
        raise ValueError("other settings, or a device but cpu and cuda, need --scratch")
    commit = run_module.code_state(scratch=scratch, repo=repo)["commit"]
    detector = read_detector(detector_run, manifests, seed, commit, scratch)
    boxes = {role: merged(p, recipe.merge_iou) for role, p in detector.boxes.items()}
    records = detector.records
    shared = ("camera", "fold", "percent", "limit_frames")
    config: dict[str, Any] = {
        "method": f"second-look:{arm}",
        "arm": arm,
        **{key: detector.config[key] for key in shared},
        "recipe": asdict(recipe),
        "images": {role: len(rows) for role, rows in records.items()},
        "detector": {
            "run": str(detector_run),
            "model_id": detector.model_id,
            "config": detector.config,
        },
    }
    camera, fold = config["camera"], config["fold"]
    use_deterministic_gpu(device)
    with runner.experiment_run(
        run_name
        or runner.run_name(f"second-look/{arm}", camera, fold, config["percent"], seed),
        config,
        seed,
        device=str(device),
        scratch=scratch,
        argv=argv,
        repo=repo,
        inputs=[
            *detector.paths.values(),
            *(detector_run / name for name in FILES.values()),
        ],
        fold=fold,
        view=camera,
        manifests=manifests,
        data_root=data_root,
    ) as directory:
        torch.manual_seed(seed)
        model = models.SecondLook(models.load_tower(recipe), arm, recipe).to(device)
        learnt = ("train", "validation")
        history = fit(
            model,
            {role: records[role] for role in learnt},
            {role: boxes[role] for role in learnt},
            data_root,
            recipe,
            seed,
            device,
            workers,
        )
        trained = model.trained()
        torch.save(trained, directory / WEIGHTS)
        model_id = weights_id(trained)

        unlabelled = [{**r, "boxes": []} for r in records["test"]]
        test = boxes["test"]
        crops = cropping.frame_crops(
            unlabelled,
            boxes_of(test),
            data_root,
            recipe.context,
            workers,
        )
        logits, seconds = look(model, crops, device)
        log = PredictionLog(directory / PREDICTIONS_FILENAME)
        log.bind(model_id)
        for prediction, z in zip(test, logits, strict=True):
            log.append(mix(prediction, z, history["best_weight"]))

        report = score_file(log.path, records["test"])
        report.write_json(directory)
        n = sum(len(z) for z in logits)
        run_module.update_run(
            directory,
            model_id=model_id,
            parameters=sum(p.numel() for p in model.parameters()),
            trained_parameters=sum(p.numel() for p in trained.values()),
            test_crops=n,
            ms_per_crop=1000 * seconds / max(n, 1),
        )
        runner.write_training(directory, history)
    return {
        "run": str(directory),
        "best_step": history["best_step"],
        "best_weight": history["best_weight"],
        "test": report.overall.to_dict(),
    }
