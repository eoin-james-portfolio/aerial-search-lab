"""Pictures of true and predicted boxes, for looking at a run's failures (#323).

Boxes are source pixels, `(x1, y1, x2, y2)`, as `record_boxes` and the
predictions file give them. An outline is drawn just outside its box, so it
never covers the person: many are only a few pixels wide.
"""

from __future__ import annotations

import random
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from aerial_search.data.records import record_boxes
from aerial_search.evaluation.detection import Prediction

TRUE_COLOUR = (0, 230, 255)  # cyan, corners only
PREDICTED_COLOUR = (255, 140, 0)  # orange, full outline with its score
CROP = 96  # source pixels shown around a person
CROP_WIDTH = 384  # each crop is enlarged to this
FRAME_WIDTH = 640  # width of a frame in a sheet of several
CAPTION = 16


def draw_boxes(
    image: Image.Image,
    true: np.ndarray,
    predicted: Prediction | None = None,
    *,
    min_score: float = 0.0,
    scale: float = 1.0,
) -> Image.Image:
    """A copy of `image`, resized by `scale`, with the boxes drawn on it."""
    size = (round(image.width * scale), round(image.height * scale))
    resample = Image.Resampling.NEAREST if scale > 1 else Image.Resampling.LANCZOS
    out = image.convert("RGB")
    if size != image.size:
        out = out.resize(size, resample)
    draw = ImageDraw.Draw(out)
    if predicted is not None:
        boxes, scores = np.asarray(predicted.boxes), np.asarray(predicted.scores)
        for box, score in zip(boxes, scores, strict=True):
            if score < min_score:
                continue
            # One pixel further out than a true box: the corners of a true box a
            # few pixels wide meet, and would hide a prediction on the same ring.
            x1, y1, x2, y2 = _outside(box, scale)
            ring = (x1 - 1, y1 - 1, x2 + 1, y2 + 1)
            draw.rectangle(ring, outline=PREDICTED_COLOUR)
            _score(draw, ring, f"{score:.2f}", out.size)
    for box in true:
        x1, y1, x2, y2 = _outside(box, scale)
        dx, dy = max(2, (x2 - x1) // 4), max(2, (y2 - y1) // 4)
        for x, sx in ((x1, 1), (x2, -1)):
            for y, sy in ((y1, 1), (y2, -1)):
                draw.line((x, y, x + sx * dx, y), fill=TRUE_COLOUR)
                draw.line((x, y, x, y + sy * dy), fill=TRUE_COLOUR)
    return out


def _score(
    draw: ImageDraw.ImageDraw,
    ring: tuple[int, int, int, int],
    text: str,
    size: tuple[int, int],
) -> None:
    """The score under its box, or above it where the image ends."""
    _, _, right, bottom = draw.textbbox((0, 0), text)
    x = max(0, min(ring[0], size[0] - int(right)))
    y = ring[3] + 1
    if y + bottom > size[1]:
        y = max(0, ring[1] - 1 - int(bottom))
    draw.text((x, y), text, fill=PREDICTED_COLOUR)


def _outside(box: np.ndarray, scale: float) -> tuple[int, int, int, int]:
    """The ring of pixels just outside a box: its edges fall between pixels,
    so the first pixel inside is x1 and the last is x2 - 1."""
    x1, y1, x2, y2 = np.asarray(box, dtype=float) * scale
    return (
        int(np.floor(x1)) - 1,
        int(np.floor(y1)) - 1,
        int(np.ceil(x2)),
        int(np.ceil(y2)),
    )


def frame_sheet(
    records: Sequence[dict],
    data_root: Path,
    predictions: Mapping[str, Prediction] | None = None,
    *,
    count: int,
    seed: int,
    min_score: float,
) -> Image.Image:
    """`count` whole frames sampled from `records`; one alone is native size."""
    picks = random.Random(seed).sample(list(records), min(count, len(records)))
    cells = []
    for record in picks:
        with Image.open(data_root / record["image"]) as image:
            _check_size(image, record)
            scale = 1.0 if len(picks) == 1 else min(1.0, FRAME_WIDTH / image.width)
            true, found = record_boxes(record), _of(predictions, record)
            cell = draw_boxes(image, true, found, min_score=min_score, scale=scale)
        cells.append((cell, Path(record["image"]).stem))
    return _grid(cells)


def person_sheet(
    records: Sequence[dict],
    data_root: Path,
    predictions: Mapping[str, Prediction] | None = None,
    *,
    count: int,
    seed: int,
    min_score: float,
) -> Image.Image:
    """`count` people sampled from `records`, each enlarged with its surroundings."""
    people = [(r, box) for r in records for box in record_boxes(r)]
    cells = []
    for record, box in random.Random(seed).sample(people, min(count, len(people))):
        with Image.open(data_root / record["image"]) as image:
            _check_size(image, record)
            # At least CROP pixels, more for a larger person.
            side = max(CROP, 2 * int(max(box[2] - box[0], box[3] - box[1])))
            left = int((box[0] + box[2]) / 2) - side // 2
            top = int((box[1] + box[3]) / 2) - side // 2
            crop = image.crop((left, top, left + side, top + side))
        shift = np.array([left, top, left, top])
        found = _of(predictions, record)
        if found is not None:
            found = Prediction(
                found.image_id, np.asarray(found.boxes) - shift, found.scores
            )
        true, scale = record_boxes(record) - shift, CROP_WIDTH / side
        cell = draw_boxes(crop, true, found, min_score=min_score, scale=scale)
        size = ((box[2] - box[0]) * (box[3] - box[1])) ** 0.5
        cells.append((cell, f"{Path(record['image']).stem}  {size:.0f} px"))
    return _grid(cells)


def _of(
    predictions: Mapping[str, Prediction] | None, record: dict
) -> Prediction | None:
    """A frame's predictions; a frame missing from a run's file is an error."""
    return None if predictions is None else predictions[str(record["image"])]


def _check_size(image: Image.Image, record: dict) -> None:
    if list(image.size) != list(record["size"]):
        raise ValueError(
            f"{record['image']} is {image.size} on disk, {record['size']} in the "
            "manifest: its boxes would land in the wrong place"
        )


def _grid(cells: Sequence[tuple[Image.Image, str]]) -> Image.Image:
    if not cells:
        raise ValueError("nothing to draw: no frame or person to sample")
    columns = min(4, len(cells))
    rows = -(-len(cells) // columns)
    width = max(image.width for image, _ in cells)
    height = max(image.height for image, _ in cells) + CAPTION
    sheet = Image.new("RGB", (columns * width, rows * height), "black")
    draw = ImageDraw.Draw(sheet)
    for i, (image, caption) in enumerate(cells):
        x, y = i % columns * width, i // columns * height
        sheet.paste(image, (x, y + CAPTION))
        draw.text((x + 2, y + 2), caption, fill="white")
    return sheet
