"""Scores at a fixed alert level: how sure a model must be before it marks something.

`recall_at_fppi` reads its cutoff from the pictures it scores, which a tool in use cannot
do. Here the alert level is set on the tuning pictures and then applied to the test
pictures. Both cutoffs are reported with the same counts:

- people found at overlap 0.25 and 0.5, by size, and per clip;
- clips with people in them where nobody was found;
- false alarms per picture and per minute of footage.

As in the scorer, a second mark on one person is a false alarm.
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from aerial_search.evaluation.detection import (
    IOU_THRESHOLDS,
    PRIMARY_IOU,
    SIZE_BUCKETS,
    GroundTruth,
    Prediction,
    _in_bucket,
    _matches,
    _Scorer,
)

# WiSARD kept every sixth picture of video recorded at 30 a second (arXiv 2309.04453,
# section III-B). The start times in the file names of two flights show a faster rate:
# 452 pictures in 60 to 64 seconds at Carnation, and 7.5 a second at Karen.
PICTURES_PER_SECOND = 5.0
FASTER_FLIGHTS = {"200910_Carnation_FLIR": 7.2, "200929_Karen_FLIR": 7.5}
BUDGETS = (0.1, 1.0)  # false alarms per picture
FILENAME = "alert_level_scores.json"
_ALL = {"all": (0.0, math.inf)}


def _scorer(truths: Sequence[GroundTruth], predictions: Sequence[Prediction]):
    if not truths:
        raise ValueError("there are no pictures to score")
    found = {p.image_id: p for p in predictions}
    images = [t.image_id for t in truths]
    if len(set(images)) != len(images) or len(found) != len(predictions):
        raise ValueError("a picture is given more than once")
    if set(found) != set(images):
        raise ValueError("the predictions do not cover exactly the pictures scored")
    return _Scorer(list(truths), found).match(images, _ALL)


def _minutes(truths: Sequence[GroundTruth]) -> float:
    """How much footage the pictures are, from the rate of the clip each comes from."""
    seconds = 0.0
    for truth in truths:
        rates = [r for f, r in FASTER_FLIGHTS.items() if truth.flight.startswith(f)]
        seconds += 1 / (rates[0] if rates else PICTURES_PER_SECOND)
    return seconds / 60


def alert_level(
    truths: Sequence[GroundTruth], predictions: Sequence[Prediction], budget: float
) -> float:
    """The lowest score at which false alarms per picture stay within `budget`.

    Marks with this score or more are kept. Infinite if no score is low enough."""
    ev = _scorer(truths, predictions)
    scores, hits, _ = _matches(ev, 0, IOU_THRESHOLDS.index(PRIMARY_IOU))
    alarms = np.sort(scores[~hits])
    levels = np.unique(scores)
    kept = len(alarms) - np.searchsorted(alarms, levels, "left")
    allowed = levels[kept / len(truths) <= budget]
    return float(allowed.min()) if len(allowed) else math.inf


def scores_at(
    truths: Sequence[GroundTruth], predictions: Sequence[Prediction], level: float
) -> dict[str, Any]:
    """What a reviewer sees when every mark scoring `level` or more is shown."""
    ev = _scorer(truths, predictions)
    primary, strict = (IOU_THRESHOLDS.index(t) for t in (PRIMARY_IOU, 0.5))
    scores, hits, people = _matches(ev, 0, primary)
    strict_scores, strict_hits, _ = _matches(ev, 0, strict)
    alarms = int(((scores >= level) & ~hits).sum())

    sizes = {name: [0, 0] for name in SIZE_BUCKETS}
    clips = {t.flight: [0, 0] for t in truths}
    entries = {e["image_id"]: e for e in ev.evalImgs if e is not None}
    for number, truth in enumerate(truths, start=1):
        boxes = np.asarray(truth.boxes)
        found = np.zeros(len(boxes), dtype=bool)
        if number in entries:
            e = entries[number]
            for person, mark in zip(e["gtIds"], e["gtMatches"][primary], strict=True):
                if mark > 0 and ev.cocoDt.anns[int(mark)]["score"] >= level:
                    found[ev.cocoGt.anns[person]["position"]] = True
        clips[truth.flight][0] += len(boxes)
        clips[truth.flight][1] += int(found.sum())
        for name, (low, high) in SIZE_BUCKETS.items():
            inside = _in_bucket(boxes, low, high)
            sizes[name][0] += int(inside.sum())
            sizes[name][1] += int(found[inside].sum())

    peopled = {clip: n for clip, n in clips.items() if n[0]}
    return {
        "level": level if math.isfinite(level) else None,
        "pictures": len(truths),
        "people": people,
        "found": int(((scores >= level) & hits).sum()),
        "found_iou50": int(((strict_scores >= level) & strict_hits).sum()),
        "false_alarms": alarms,
        "false_alarms_per_picture": alarms / len(truths),
        "false_alarms_per_minute": alarms / _minutes(truths),
        "by_size": {k: {"people": p, "found": f} for k, (p, f) in sizes.items()},
        "by_clip": {k: {"people": p, "found": f} for k, (p, f) in clips.items()},
        "clips_with_people": len(peopled),
        "clips_nobody_found": sorted(c for c, (_, f) in peopled.items() if not f),
    }


def both_levels(
    tuning: tuple[Sequence[GroundTruth], Sequence[Prediction]],
    test: tuple[Sequence[GroundTruth], Sequence[Prediction]],
) -> dict[str, Any]:
    """The test pictures' scores for each budget, at two cutoffs: `test_level`, read from
    the test pictures as `recall_at_fppi` does, and `tuning_level`, fixed beforehand."""
    return {
        str(budget): {
            "test_level": scores_at(*test, alert_level(*test, budget)),
            "tuning_level": scores_at(*test, alert_level(*tuning, budget)),
        }
        for budget in BUDGETS
    }


def write_json(scores: dict[str, Any], run_dir: Path) -> Path:
    path = run_dir / FILENAME
    path.write_text(json.dumps(scores, indent=2, allow_nan=False) + "\n")
    return path
