"""Does a detector miss the people who barely stand out from the ground? (#324)

The measure behind the contrast claim of `milestones/03-show-what-we-have.md`,
fixed from that claim and from the images before any prediction was read.
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from aerial_search.data.records import record_boxes
from aerial_search.evaluation import predictions
from aerial_search.evaluation.detection import evaluate_detections, people_found

RING = 8  # source pixels of ground on every side of a box
MIN_SIZE = 16.0  # sqrt(box area) in source pixels, as the scorer's size buckets
FPPI = 1.0


def box_contrasts(pixels: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    """Mean brightness inside each box minus the median of a ring around it.

    - Sign: kept, as the milestone defines contrast. Warm is bright, so a
      person darker than the ground ranks below one level with it.
    - Inside: the pixels whose centre is in the box, or the one pixel under
      the box's centre if there is none.
    - Ring: the `RING` pixels beyond the box on every side, corners included.
      A fixed width means the same "around" for everyone, and leaves even a
      3 x 6 pixel box over 300 pixels of ground. The median ignores a bright
      rock or a limb outside the box.
    - Other people: a pixel any box touches, even in part, is never ground.
    - Image edge: the ring is cut off there, not padded.

    A person whose whole ring is other people's boxes has no contrast (NaN).
    """
    values = pixels.astype(np.float64)
    ground = np.ones(values.shape, dtype=bool)
    for box in boxes:
        ground[_touched(box, 0)] = False
    out = []
    for box in boxes:
        x1, y1, x2, y2 = box
        inside = values[_centres(y1, y2), _centres(x1, x2)]
        window = _touched(box, RING)
        around = values[window][ground[window]]
        if inside.size == 0:
            raise ValueError(f"box {box.tolist()} has no pixels inside")
        out.append(inside.mean() - np.median(around) if around.size else math.nan)
    return np.asarray(out, dtype=np.float64)


def _touched(box: np.ndarray, margin: int) -> tuple[slice, slice]:
    """Rows and columns of the pixels a box touches, widened by `margin`."""
    x1, y1, x2, y2 = box
    return (
        slice(max(0, math.floor(y1) - margin), max(0, math.ceil(y2) + margin)),
        slice(max(0, math.floor(x1) - margin), max(0, math.ceil(x2) + margin)),
    )


def _centres(low: float, high: float) -> slice:
    first, end = math.ceil(low - 0.5), math.ceil(high - 0.5)
    if end <= first:
        first = math.floor((low + high) / 2)
        end = first + 1
    return slice(max(0, first), max(0, end))


def quarters(contrasts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Masks of the faintest and the brightest quarter.

    Each is the n // 4 lowest (or highest) values and everyone tied with the
    last of them, so the order of the input never matters. NaN is in neither.
    """
    ordered = np.sort(contrasts[~np.isnan(contrasts)])
    size = len(ordered) // 4
    if size == 0 or ordered[size - 1] >= ordered[-size]:
        raise ValueError("too few people, or too many ties, to tell quarters apart")
    return contrasts <= ordered[size - 1], contrasts >= ordered[-size]


def people(records: Sequence[dict], data_root: Path) -> tuple[np.ndarray, np.ndarray]:
    """The size, sqrt(box area), and contrast of every person, in record order."""
    sizes, contrasts = [np.zeros(0)], [np.zeros(0)]
    for record in records:
        with Image.open(data_root / record["image"]) as image:
            if record["camera"] != "thermal" or list(image.size) != record["size"]:
                raise ValueError(f"{record['image']}: not thermal, or not its size")
            pixels = np.asarray(image.convert("L"))
        boxes = record_boxes(record)
        sizes.append(np.sqrt(np.prod(boxes[:, 2:] - boxes[:, :2], axis=1)))
        contrasts.append(box_contrasts(pixels, boxes))
    return np.concatenate(sizes), np.concatenate(contrasts)


def quarter_recall(
    run_dir: Path, data_root: Path, manifests: Path | None = None
) -> dict[str, Any]:
    """A finished run's recall at `FPPI` for the faintest and brightest quarter
    of the people of `MIN_SIZE` or more, and for everyone.

    The score cutoff is the scorer's own, set once over the whole test split.
    """
    run = json.loads((run_dir / "run.json").read_text())
    if run.get("status") != "completed":
        raise ValueError(f"{run_dir} has status {run.get('status')!r}")
    records = predictions.run_test_frames(run_dir, run, manifests)
    path = run_dir / predictions.PREDICTIONS_FILENAME
    predicted = list(predictions.complete_predictions(path, records).values())
    truths = predictions.truths(records)
    scored = evaluate_detections(truths, predicted).overall
    by_image = people_found(truths, predicted, FPPI)
    found = np.concatenate([by_image[str(r["image"])] for r in records])
    sizes, contrasts = people(records, data_root)
    large = sizes >= MIN_SIZE
    faint, bright = quarters(contrasts[large])
    return {
        "fold": run["fold"],
        "seed": run["seed"],
        "scratch": run["scratch"],
        "faint": float(found[large][faint].mean()),
        "n_faint": int(faint.sum()),
        "bright": float(found[large][bright].mean()),
        "n_bright": int(bright.sum()),
        "no_contrast": int(np.isnan(contrasts[large]).sum()),
        "config": run["config"],
        "everyone": scored.recall_at_fppi[FPPI],
    }
