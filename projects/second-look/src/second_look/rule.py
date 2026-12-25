"""Milestone 06's Kill section: go, stop or unclear for one camera.

Recall under 32 px is read at 1 false alarm per image, as in milestone 05.
"""

from __future__ import annotations

import numpy as np
from aerial_search.evaluation.detection import DetectionReport

FOLDS = ("210417_MtErie", "210924_FHL")
SEEDS = (7, 8, 9)
MIN_GAIN, STOP_GAIN, MIN_GAIN_WITHOUT_OBJECTS = 0.05, 0.02, 0.02
MAX_FALL_AT_1 = 0.02
SMALL = ("very_tiny", "tiny", "small")  # the scorer's buckets under 32 px


def small_recall(report: DetectionReport) -> float:
    buckets = [report.by_size[name] for name in SMALL]
    buckets = [b for b in buckets if b.n_ground_truth]
    people = sum(b.n_ground_truth for b in buckets)
    if not people:
        raise ValueError("no person under 32 px, so that line cannot be read")
    found = sum(round(b.recall_at_fppi[1.0] * b.n_ground_truth) for b in buckets)
    return found / people


def measure(report: DetectionReport) -> dict[str, float]:
    overall = report.overall
    return {
        "recall_at_0.1": overall.recall_at_fppi[0.1],
        "recall_at_1": overall.recall_at_fppi[1.0],
        "recall_under_32px": small_recall(report),
        "ap_iou25": overall.ap_iou25,
        "ap_iou50": overall.ap_iou50,
    }


def decide(changes: dict[str, np.ndarray]) -> str:
    """The rule. Each value holds arm minus arm 0, one row per fold, one column
    per seed."""
    for name, values in changes.items():
        if np.shape(values) != (len(FOLDS), len(SEEDS)):
            raise ValueError(f"{name}: the rule needs 2 folds of 3 seeds")

    def mean(name: str) -> float:
        return round(float(np.mean(changes[name])), 9)  # 0.05 as written passes

    if mean("recall_at_0.1") < STOP_GAIN:
        return "stop"
    passes = (
        mean("recall_at_0.1") >= MIN_GAIN
        and (np.mean(changes["recall_at_0.1"], axis=1) > 0).all()
        and mean("recall_at_1") >= -MAX_FALL_AT_1
        and mean("recall_under_32px") >= 0
        and mean("recall_at_0.1_without_objects") >= MIN_GAIN_WITHOUT_OBJECTS
    )
    return "go" if passes else "unclear"
