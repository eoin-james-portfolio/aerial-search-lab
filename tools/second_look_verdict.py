"""Go, stop or unclear for one camera of the second look's trial (milestone 06, step 3).

    uv run python tools/second_look_verdict.py thermal

Reads `outputs/milestone-06-trial`, folds MtErie and FHL, seeds 7, 8 and 9. Arm 0
is the detector's boxes merged; the verdict is arm `lora` against it, and `frozen`
is reported beside it. Every run is checked and re-scored from its predictions
first. The rule is the milestone's Kill section (`second_look.rule`). A missing
seed is an error, and so are runs from different commits.

`second_look.repeated` defines each fold's most repeated wrong objects.
"""

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
from aerial_search.evaluation.detection import (
    Prediction,
    evaluate_detections,
)
from aerial_search.evaluation.predictions import (
    complete_predictions,
    read_model_id,
    run_test_frames,
    truths,
)
from second_look.experiment import merged
from second_look.repeated import confident_false_alarms, most_repeated, without
from second_look.rule import FOLDS, SEEDS, decide, measure

ARMS = ("frozen", "lora")
CLEAN = {"status": "completed", "scratch": False, "dirty": "", "commit_on_main": True}
BASELINE = {"percent": 10, "limit_frames": 0, "box_labelled": True}
BASELINE_STEPS = 600


def load(run_dir: Path, camera: str, fold: str, seed: int, manifests: Path) -> dict:
    """A run's record, frames, predictions and report; refused unless clean and
    equal to a re-score."""
    run = json.loads((run_dir / "run.json").read_text())
    config = run["config"]
    wrong = [k for k, v in {**CLEAN, "seed": seed}.items() if run.get(k) != v]
    if wrong or (config["camera"], config["fold"]) != (camera, fold):
        raise ValueError(f"{run_dir} is not a clean run of this trial: {wrong}")
    path = run_dir / "test_predictions.jsonl"
    if read_model_id(path) != run["model_id"]:
        raise ValueError(f"{path} is not from this run's model")
    records = run_test_frames(run_dir, run, manifests)
    found = complete_predictions(path, records)
    predictions = [found[str(r["image"])] for r in records]
    report = evaluate_detections(truths(records), predictions)
    saved = json.loads((run_dir / "detection_metrics.json").read_text())
    if json.loads(json.dumps(report.to_dict())) != saved:
        raise ValueError(f"{run_dir}: the re-score differs from the saved metrics")
    return {"run": run, "records": records, "found": predictions, "report": report}


def check_arm(name: str, arm: dict, detector: dict, before: list[Prediction]) -> None:
    """The arm must be `name`, trained on this detector run, with arm 0's boxes."""
    config, theirs = arm["run"]["config"], detector["run"]
    source = {key: theirs[key] for key in ("model_id", "config")}
    mine = {key: config["detector"][key] for key in source}
    if config["arm"] != name or mine != source:
        raise ValueError(f"arm {name} is not of this detector run")
    for old, new in zip(before, arm["found"], strict=True):
        if not np.array_equal(np.asarray(old.boxes), np.asarray(new.boxes)):
            raise ValueError(f"arm {name} has other boxes in {old.image_id}")


def judge(camera: str, trial: Path, manifests: Path) -> dict:
    values: dict[str, list[list[dict]]] = {name: [] for name in ("merged", *ARMS)}
    objects, settings, commits = {}, [], set()
    for fold in FOLDS:
        seeds = []
        for seed in SEEDS:
            runs = {
                name: load(
                    trial / f"{camera}-{fold}-{name}-seed{seed}",
                    *(camera, fold, seed, manifests),
                )
                for name in ("detector", *ARMS)
            }
            commits |= {run["run"]["commit"] for run in runs.values()}
            detector = runs.pop("detector")
            config = detector["run"]["config"]
            differ = [k for k, v in BASELINE.items() if config.get(k) != v]
            if differ or config["recipe"]["steps"] != BASELINE_STEPS:
                raise ValueError(f"{fold} seed {seed}: not the baseline {differ}")
            recipes = [arm["run"]["config"]["recipe"] for arm in runs.values()]
            settings += [(config["recipe"], config["tiling"], r) for r in recipes]
            before = merged(detector["found"], recipes[0]["merge_iou"])
            report = evaluate_detections(truths(detector["records"]), before)
            for name, arm in runs.items():
                check_arm(name, arm, detector, before)
            zero: dict[str, Any] = {"found": before, "report": report}
            seeds.append({"merged": zero, **runs})
        records = seeds[0]["frozen"]["records"]
        alarms = [
            confident_false_alarms(records, runs["merged"]["found"]) for runs in seeds
        ]
        tracks = most_repeated(records, alarms)
        objects[fold] = [
            {
                "clip": track[0][0]["collection_id"],
                "first": track[0][0]["frame"],
                "last": track[-1][0]["frame"],
                "frames": len(track),
            }
            for track in tracks
        ]
        for name in values:
            rows = []
            for runs in seeds:
                left = without(runs[name]["found"], tracks)
                overall = evaluate_detections(truths(records), left).overall
                row = measure(runs[name]["report"])
                row["recall_at_0.1_without_objects"] = overall.recall_at_fppi[0.1]
                rows.append(row)
            values[name].append(rows)
    if len(commits) != 1:
        raise ValueError(f"the runs come from different commits: {commits}")
    if any(s != settings[0] for s in settings):
        raise ValueError("the runs do not share their settings")

    def table(name: str) -> dict[str, np.ndarray]:
        first = values[name][0][0]
        return {
            key: np.array([[row[key] for row in rows] for rows in values[name]])
            for key in first
        }

    before_all = table("merged")
    changes = {
        arm: {key: after - before_all[key] for key, after in table(arm).items()}
        for arm in ARMS
    }
    return {
        "camera": camera,
        "verdict": decide(changes["lora"]),
        "folds": FOLDS,
        "seeds": SEEDS,
        "most_repeated_wrong_objects": objects,
        "mean_change": {
            arm: {key: float(v.mean()) for key, v in change.items()}
            for arm, change in changes.items()
        },
        "values_by_fold_and_seed": {
            name: {key: v.tolist() for key, v in table(name).items()} for name in values
        },
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("camera", choices=("rgb", "thermal"))
    parser.add_argument(
        "--trial", type=Path, default=Path("outputs/milestone-06-trial")
    )
    parser.add_argument(
        "--manifests", type=Path, default=Path("data/manifests/wisard-full")
    )
    args = parser.parse_args(argv)
    result = judge(args.camera, args.trial, args.manifests)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
