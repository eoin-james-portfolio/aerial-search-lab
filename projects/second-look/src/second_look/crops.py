"""Which boxes are cropped for training, and the crops themselves.

Boxes are (x1, y1, x2, y2) in source pixels. Every function keeps the order of
the boxes it is given, so crop i always belongs to box i.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from pathlib import Path

import numpy as np
import torch
import torchvision.transforms.v2.functional as vision
from aerial_search.data.records import record_boxes
from torch.utils.data import DataLoader, Dataset
from torchvision.io import ImageReadMode, decode_image

from second_look.recipe import Recipe

SIDE = 224  # the model's input
GREY = 128  # beyond the frame's edge; about 0 once normalised
PERSON, NOT_PERSON, LEFT_OUT = 1, 0, -1
TRIES = 100  # per random background box


def cut(image: torch.Tensor, box: np.ndarray, context: float) -> np.ndarray:
    """The square around `box`, `context` times its longer side, as a uint8
    (3, side, side) array: at source resolution, or shrunk to `SIDE`."""
    side = max(2, round(context * float(max(box[2] - box[0], box[3] - box[1]))))
    x = round(float(box[0] + box[2] - side) / 2)
    y = round(float(box[1] + box[3] - side) / 2)
    height, width = image.shape[-2:]
    crop = torch.full((3, side, side), GREY, dtype=torch.uint8)
    x0, y0 = min(max(x, 0), width), min(max(y, 0), height)
    x1, y1 = max(min(x + side, width), x0), max(min(y + side, height), y0)
    crop[:, y0 - y : y1 - y, x0 - x : x1 - x] = image[:, y0:y1, x0:x1]
    if side > SIDE:
        crop = vision.resize(crop, [SIDE, SIDE], antialias=True)
    return crop.numpy()


def to_input(crops: Sequence[np.ndarray]) -> torch.Tensor:
    """The crops at the model's input size, uint8 (n, 3, SIDE, SIDE)."""
    return torch.stack(
        [
            vision.resize(torch.from_numpy(crop), [SIDE, SIDE], antialias=True)
            for crop in crops
        ]
    )


class _Cutter(Dataset):
    def __init__(self, records, boxes, data_root: Path, context: float):
        self.records, self.boxes = records, boxes
        self.data_root, self.context = data_root, context

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> list[np.ndarray]:
        record = self.records[index]
        path = str(self.data_root / record["image"])
        image = decode_image(path, mode=ImageReadMode.RGB)
        if [image.shape[2], image.shape[1]] != list(record["size"]):
            raise ValueError(f"{path} is not {record['size']}, as its manifest says")
        return [cut(image, box, self.context) for box in self.boxes[index]]


def _only(batch):
    return batch[0]


def frame_crops(
    records: Sequence[dict],
    boxes: Sequence[np.ndarray],
    data_root: Path,
    context: float,
    workers: int,
) -> Iterator[list[np.ndarray]]:
    """Each frame's crops, one per box, frame by frame in the records' order."""
    if len(records) != len(boxes):
        raise ValueError(f"{len(records)} frames but boxes for {len(boxes)}")
    # Arrays, not tensors: a worker's tensors each hold a file open.
    cutter = _Cutter(records, boxes, data_root, context)
    return iter(DataLoader(cutter, num_workers=workers, collate_fn=_only))


def overlaps(boxes: np.ndarray, others: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Every box against every other: the IoU, and the share of the box inside."""
    low = np.maximum(boxes[:, None, :2], others[None, :, :2])
    high = np.minimum(boxes[:, None, 2:], others[None, :, 2:])
    shared = np.clip(high - low, 0, None).prod(axis=2)
    area = (boxes[:, 2:] - boxes[:, :2]).prod(axis=1)[:, None]
    whole = area + (others[:, 2:] - others[:, :2]).prod(axis=1) - shared
    return shared / whole, shared / area


def kinds(boxes: np.ndarray, people: np.ndarray, recipe: Recipe) -> np.ndarray:
    """PERSON, NOT_PERSON or LEFT_OUT for each box, against a frame's people."""
    if not len(people):
        return np.full(len(boxes), NOT_PERSON)
    iou, inside = (o.max(axis=1) for o in overlaps(boxes, people))
    out = np.full(len(boxes), LEFT_OUT)
    out[iou >= recipe.positive_iou] = PERSON
    out[(iou < recipe.negative_iou) & (inside <= recipe.inside)] = NOT_PERSON
    return out


def _jitter(people: np.ndarray, recipe: Recipe, rng) -> np.ndarray:
    people = np.repeat(people, recipe.copies, axis=0)
    sides = people[:, 2:] - people[:, :2]
    centre = (people[:, 2:] + people[:, :2]) / 2
    centre = centre + sides * rng.uniform(-recipe.shift, recipe.shift, sides.shape)
    sides = sides * recipe.stretch ** rng.uniform(-1, 1, sides.shape)
    return np.hstack([centre - sides / 2, centre + sides / 2])


def training_boxes(
    records: Sequence[dict], found: Sequence[np.ndarray], recipe: Recipe, seed: int
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Each labelled frame's boxes to crop, and PERSON or NOT_PERSON for each.

    People: every labelled person, jittered, and the detector's boxes (`found`)
    that match one. Not people: the detector's wrong boxes, and random boxes the
    size of a random labelled person."""
    rng = np.random.default_rng(seed)
    people = []
    boxes: list[list[np.ndarray]] = []
    labels: list[list[np.ndarray]] = []
    for record, detected in zip(records, found, strict=True):
        truth = record_boxes(record)
        truth = truth[(truth[:, 2:] > truth[:, :2]).all(axis=1)]
        people.append(truth)
        jittered = _jitter(truth, recipe, rng)
        kind = kinds(detected, truth, recipe)
        used = kind != LEFT_OUT
        boxes.append([jittered, detected[used]])
        labels.append([np.full(len(jittered), PERSON), kind[used]])
    everyone = np.concatenate(people) if people else np.empty((0, 4))
    if not len(everyone):
        raise ValueError("the labelled frames show no person")
    wrong = sum(int((kind == NOT_PERSON).sum()) for _, kind in labels)
    for _ in range(max(len(everyone), round(recipe.background * wrong))):
        for _ in range(TRIES):
            n = int(rng.integers(len(records)))
            person = everyone[rng.integers(len(everyone))]
            size = person[2:] - person[:2]
            room = np.asarray(records[n]["size"]) - size
            if (room < 0).any():
                continue
            corner = rng.uniform(0, room)
            box = np.concatenate([corner, corner + size])[None]
            if kinds(box, people[n], recipe)[0] == NOT_PERSON:
                boxes[n].append(box)
                labels[n].append(np.array([NOT_PERSON]))
                break
    return [np.concatenate(b) for b in boxes], [np.concatenate(k) for k in labels]
