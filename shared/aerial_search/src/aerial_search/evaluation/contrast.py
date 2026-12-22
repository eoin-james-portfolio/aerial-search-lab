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


def run_people(
    run_dir: Path, data_root: Path, manifests: Path | None = None
) -> dict[str, Any]:
    """Every person of a finished run's test split: size, contrast, flight, and
    whether the run found them at `FPPI`, with the run's own description.

    The score cutoff is the scorer's own, set once over the whole test split.
    """
    run = json.loads((run_dir / "run.json").read_text())
    if run.get("status") != "completed":
        raise ValueError(f"{run_dir} has status {run.get('status')!r}")
    records = predictions.run_test_frames(run_dir, run, manifests)
    path = run_dir / predictions.PREDICTIONS_FILENAME
    predicted = list(predictions.complete_predictions(path, records).values())
    truths = predictions.truths(records)
    by_image = people_found(truths, predicted, FPPI)
    sizes, contrasts = people(records, data_root)
    flights = [str(r["collection_id"]) for r in records for _ in r["boxes"]]
    return {
        **{k: run[k] for k in ("fold", "seed", "scratch", "config")},
        "size": sizes,
        "contrast": contrasts,
        "flight": np.asarray(flights),
        "image": np.repeat(np.arange(len(records)), [len(r["boxes"]) for r in records]),
        "found": np.concatenate([by_image[str(r["image"])] for r in records]),
        "everyone": evaluate_detections(truths, predicted).overall.recall_at_fppi[FPPI],
    }


def quarter_recall(
    run_dir: Path, data_root: Path, manifests: Path | None = None
) -> dict[str, Any]:
    """A finished run's recall at `FPPI` for the faintest and brightest quarter
    of the people of `MIN_SIZE` or more, and for everyone."""
    run = run_people(run_dir, data_root, manifests)
    large = run["size"] >= MIN_SIZE
    contrasts, found = run["contrast"][large], run["found"][large]
    faint, bright = quarters(contrasts)
    return {
        **{k: run[k] for k in ("fold", "seed", "scratch", "config", "everyone")},
        "faint": float(found[faint].mean()),
        "n_faint": int(faint.sum()),
        "bright": float(found[bright].mean()),
        "n_bright": int(bright.sum()),
        "no_contrast": int(np.isnan(contrasts).sum()),
    }


def stratified_recall(
    contrasts: np.ndarray, found: np.ndarray, strata: np.ndarray, least: int = 40
) -> tuple[float, float, int]:
    """Recall of the faintest and brightest quarter taken inside each stratum
    (a flight and size range), averaged by the people in it, and how many
    people that covers. A stratum under `least` people or tied is left out."""
    faint, bright, weights = [], [], []
    for stratum in np.unique(strata):
        inside = strata == stratum
        try:
            low, high = quarters(contrasts[inside])
        except ValueError:
            continue
        if inside.sum() >= least:
            faint.append(found[inside][low].mean())
            bright.append(found[inside][high].mean())
            weights.append(int(inside.sum()))
    if not weights:
        raise ValueError("no stratum is large enough")
    average = [float(np.average(v, weights=weights)) for v in (faint, bright)]
    return average[0], average[1], sum(weights)


def ratio_interval(
    faint: np.ndarray,
    bright: np.ndarray,
    found: np.ndarray,
    blocks: np.ndarray,
    draws: int = 2000,
) -> tuple[float, float]:
    """95% interval of faint recall over bright recall when whole blocks of
    neighbouring frames are drawn again with replacement (seed 0). Frames of
    one video are alike, so people are not independent; blocks nearly are.
    `faint` and `bright` are fixed flags; `found` may be a mean over runs."""
    _, block = np.unique(blocks, return_inverse=True)
    n = block.max() + 1
    # Per block: found and total, for the faint and the bright quarter.
    sums = np.stack(
        [
            np.bincount(block, weights=w, minlength=n)
            for w in (faint * found, faint, bright * found, bright)
        ]
    )
    picks = np.random.default_rng(0).integers(0, n, size=(draws, n))
    a, b, c, d = sums[:, picks].sum(axis=2)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratios = (a / b) / (c / d)
    low, high = np.nanpercentile(ratios, [2.5, 97.5])
    return float(low), float(high)


def expected_recall(
    source: tuple[np.ndarray, np.ndarray], target: np.ndarray, least: int = 10
) -> tuple[float, np.ndarray]:
    """The recall `target` people would have if each were found as often as
    `source` people of the same cell (cells are integers; `source` is cells and
    found flags), and which target people have at least `least` source people
    in their cell. The mean covers only those."""
    cells, found = source
    rates = {
        c: found[cells == c].mean()
        for c in np.unique(cells)
        if (cells == c).sum() >= least
    }
    covered = np.isin(target, list(rates))
    if not covered.any():
        raise ValueError("no cell is shared")
    return float(np.mean([rates[c] for c in target[covered]])), covered
