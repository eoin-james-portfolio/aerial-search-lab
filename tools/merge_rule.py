"""How hard to merge overlapping boxes: chosen on validation, read on test (milestone 06).

    uv run python tools/merge_rule.py choose outputs/milestone-05-labels/* \
        outputs/milestone-05-trial/*-labeller-seed[89]
    uv run python tools/merge_rule.py rescore outputs/milestone-05-room/*-10pct-*

`choose` reads only the validation predictions of `--label-unlabelled` runs. The
rule with the highest recall at 0.1 false alarms per image wins, as the mean over
the camera and fold pairs. `rescore` reads test predictions, as saved and merged
at `MERGED_IOU`. Saved boxes were already merged once, at IoU 0.5.
"""

import argparse
import json
from collections import defaultdict
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
from aerial_search.data.tiling import merge_detections
from aerial_search.evaluation.detection import Prediction, evaluate_detections
from aerial_search.evaluation.predictions import (
    complete_predictions,
    read_predictions,
    run_test_frames,
    truths,
)

MERGED_IOU = 0.1
MANIFESTS = Path("data/manifests/wisard-full")
MEASURES = ("recall at 0.1", "recall at 1", "ap_iou25", "ap_iou50")
Rule = Callable[[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]


def by_iou(limit: float) -> Rule:
    return lambda boxes, scores: merge_detections(boxes, scores, limit)


def by_smaller_box(limit: float) -> Rule:
    """Drop a box that shares over `limit` of the smaller box with a better one."""

    def rule(boxes, scores):
        boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
        order = np.argsort(-np.asarray(scores), kind="stable")
        boxes, scores = boxes[order], np.asarray(scores)[order]
        low = np.maximum(boxes[:, None, :2], boxes[None, :, :2])
        high = np.minimum(boxes[:, None, 2:], boxes[None, :, 2:])
        shared = np.clip(high - low, 0, None).prod(axis=2)
        area = (boxes[:, 2:] - boxes[:, :2]).prod(axis=1)
        close = shared > limit * np.minimum(area[:, None], area[None])
        kept: list[int] = []
        for i in range(len(scores)):
            if not close[i, kept].any():
                kept.append(i)
        return boxes[kept], scores[kept]

    return rule


RULES: dict[str, Rule | None] = {
    "as saved": None,
    "IoU 0.3": by_iou(0.3),
    "IoU 0.1": by_iou(0.1),
    "half of the smaller box": by_smaller_box(0.5),
    "0.7 of the smaller box": by_smaller_box(0.7),
}


def score(records: Sequence[dict], predictions, rule: Rule | None) -> list[float]:
    if rule is not None:
        predictions = [
            Prediction(p.image_id, *rule(p.boxes, p.scores)) for p in predictions
        ]
    overall = evaluate_detections(truths(records), predictions).overall.to_dict()
    recall = overall["recall_at_fppi"]
    return [recall["0.1"], recall["1.0"], overall["ap_iou25"], overall["ap_iou50"]]


def validation(run_dir: Path, config: dict) -> tuple[list[dict], list[Prediction]]:
    predictions = read_predictions(run_dir / "validation_predictions.jsonl")
    seen = {p.image_id for p in predictions}
    path = MANIFESTS / "folds" / config["fold"] / config["camera"] / "validation.jsonl"
    records = [json.loads(line) for line in path.read_text().splitlines()]
    return [r for r in records if r["image"] in seen], predictions


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("what", choices=("choose", "rescore"))
    parser.add_argument("runs", nargs="+", type=Path)
    args = parser.parse_args()
    rules = RULES
    if args.what == "rescore":
        rules = {"as saved": None, "merged": by_iou(MERGED_IOU)}
    pairs = defaultdict(list)
    for run_dir in args.runs:
        run = json.loads((run_dir / "run.json").read_text())
        config = run["config"]
        if args.what == "choose":
            records, predictions = validation(run_dir, config)
        else:
            records = run_test_frames(run_dir, run, MANIFESTS)
            found = complete_predictions(run_dir / "test_predictions.jsonl", records)
            predictions = list(found.values())
        rows = [score(records, predictions, rule) for rule in rules.values()]
        pairs[config["camera"], config["fold"]].append(rows)
    means = {pair: np.mean(rows, axis=0) for pair, rows in sorted(pairs.items())}
    for camera in sorted({camera for camera, _ in means}):
        means[camera, "mean"] = np.mean(
            [m for (c, _), m in means.items() if c == camera], axis=0
        )
    everything = [m for (_, fold), m in means.items() if fold != "mean"]
    means["all", "mean"] = np.mean(everything, axis=0)
    print("columns:", ", ".join(MEASURES))
    for (camera, fold), rows in means.items():
        for name, row in zip(rules, rows, strict=True):
            print(f"{camera:8}{fold:18}{name:25}", *(f"{x:.4f}" for x in row))


if __name__ == "__main__":
    main()
