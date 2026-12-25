"""Training on a detector's own boxes (milestone 05, arm C).

A "labeller" run boxes the unlabelled training frames. Boxes scoring at least
the cutoff are taught as people; doubtful ones are left out of the loss.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch
from aerial_search import runner
from aerial_search.data import tiling
from aerial_search.data.records import record_boxes, subsample
from aerial_search.evaluation.detection import PRIMARY_IOU, SIZE_BUCKETS
from aerial_search.evaluation.predictions import complete_predictions, read_model_id
from torchvision.ops import box_iou

from finetuned_detector.frames import TiledTrainSet

VALIDATION_PREDICTIONS = "validation_predictions.jsonl"
UNLABELLED_PREDICTIONS = "unlabelled_predictions.jsonl"
LABELLED_PREDICTIONS = "labelled_predictions.jsonl"
TARGET = 0.9  # share of kept validation boxes that must be right
MIN_BOXES = 20
DOUBT_FLOOR = 0.05  # boxes scoring less than this are not considered at all
# A box this much inside a higher-scoring kept box is a second box on one person;
# an anchor or proposal this much inside a doubtful box is not background.
INSIDE = 0.5
SMALL_SIDE = SIZE_BUCKETS["small"][1]  # 32 px, square root of the area


def match_frame(boxes, scores, truth) -> np.ndarray:
    """For each box, the person it matches, or -1 (wrong). Boxes go in
    descending score (ties: box order); each takes its best-IoU free person."""
    boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    person = np.full(len(boxes), -1)
    if not len(boxes) or not len(truth):
        return person
    iou = box_iou(torch.tensor(boxes), torch.tensor(truth)).numpy()
    for i in np.lexsort((*boxes.T[::-1], -np.asarray(scores))):
        best = int(iou[i].argmax())
        if iou[i, best] >= PRIMARY_IOU:
            person[i] = best
            iou[:, best] = -1
    return person


def choose_cutoff(scores, right) -> tuple[float, bool]:
    """The lowest score cutoff keeping `TARGET` right boxes, and True; if none
    does, the one with the highest share right, and False."""
    if len(scores) < MIN_BOXES:
        raise ValueError(f"{len(scores)} validation boxes; need {MIN_BOXES}")
    order = np.argsort(-scores, kind="stable")
    ordered = scores[order]
    ends = np.flatnonzero(np.append(ordered[1:] != ordered[:-1], True))  # tie groups
    share = np.cumsum(right[order])[ends] / (ends + 1)
    ends, share = ends[ends + 1 >= MIN_BOXES], share[ends + 1 >= MIN_BOXES]
    met = bool((share >= TARGET).any())
    good = share >= (TARGET if met else share.max())
    return float(ordered[ends[good][-1]]), met


def split_boxes(boxes, scores, cutoff: float) -> tuple[np.ndarray, np.ndarray, int]:
    """One frame's (kept, doubtful) boxes, and how many of the doubtful scored
    the cutoff but lie mostly inside a higher-scoring kept box."""
    boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    scores = np.asarray(scores, dtype=np.float64)
    kept: list[int] = []
    doubtful: list[int] = []
    demoted = 0
    for i in np.argsort(-scores, kind="stable"):
        if scores[i] >= cutoff:
            low = np.maximum(boxes[kept, :2], boxes[i, :2])
            high = np.minimum(boxes[kept, 2:], boxes[i, 2:])
            shared = np.clip(high - low, 0, None).prod(axis=1)
            if (shared > INSIDE * np.prod(boxes[i, 2:] - boxes[i, :2])).any():
                demoted += 1
                doubtful.append(i)
            else:
                kept.append(i)
        elif scores[i] >= DOUBT_FLOOR:
            doubtful.append(i)
    return boxes[kept], boxes[doubtful], demoted


def read_labeller(
    run_dir: Path,
    student: dict,
    validation: Sequence[dict],
    unlabelled: Sequence[dict],
) -> tuple[list[tuple[np.ndarray, np.ndarray]], dict]:
    """Each unlabelled frame's (kept, doubtful) boxes, and a record of them.

    `student` holds what the labeller run must share with the run that uses it.
    The cutoff comes from the labeller's validation predictions. Of the
    unlabelled frames only the names are read, never their boxes."""
    run = json.loads((run_dir / "run.json").read_text())
    config = run["config"]
    theirs = {key: run.get(key) for key in ("status", "seed", "commit", "scratch")}
    theirs |= {
        key: config.get(key)
        for key in ("camera", "fold", "percent", "tiling", "limit_frames")
    }
    theirs["inputs"] = {Path(i["path"]).name: i["sha256"] for i in run["inputs"]}
    theirs["label_unlabelled"] = config.get("label_unlabelled")
    mine = {**student, "status": "completed", "label_unlabelled": True}
    mine = json.loads(json.dumps(mine))  # tuples as run.json holds them
    differ = sorted(key for key in mine if theirs.get(key) != mine[key])
    if differ:
        raise ValueError(f"{run_dir} cannot label for this run: {differ} differ")

    def load(name: str, records: Sequence[dict]):
        path = run_dir / name
        if read_model_id(path) != run.get("model_id"):
            raise ValueError(f"{path} is not from the labeller's model")
        found = complete_predictions(path, records)
        return (
            [found[str(r["image"])] for r in records],
            hashlib.sha256(path.read_bytes()).hexdigest(),
        )

    validation = subsample(validation, config["recipe"]["val_frames"])
    predicted, validation_sha = load(VALIDATION_PREDICTIONS, validation)
    right = [
        match_frame(p.boxes, p.scores, record_boxes(r)) >= 0
        for p, r in zip(predicted, validation, strict=True)
    ]
    cutoff, met = choose_cutoff(
        np.concatenate([p.scores for p in predicted]), np.concatenate(right)
    )
    predicted, sha = load(UNLABELLED_PREDICTIONS, unlabelled)
    split = [split_boxes(p.boxes, p.scores, cutoff) for p in predicted]
    summary = {
        "predictions_sha256": sha,
        "validation_predictions_sha256": validation_sha,
        "cutoff": cutoff,
        "target_met": met,
        "kept": sum(len(kept) for kept, _, _ in split),
        "doubtful": sum(len(doubtful) for _, doubtful, _ in split),
        "demoted": sum(demoted for _, _, demoted in split),
    }
    return [(kept, doubtful) for kept, doubtful, _ in split], summary


def ignore_doubtful(model) -> None:
    """Leave each target's "doubtful" boxes out of a Faster R-CNN's background.

    Both stages label every anchor or proposal person, background or ignored (-1,
    never sampled). A background one is made ignored if a doubtful box holds half
    of its own area (which covers anchors far smaller than the box, whose IoU is
    near 0), or their IoU reaches the stage's background threshold (it would not
    be background were the box a person). A target's "unknown_up_to" also ignores
    every background region up to that side (square root of the area): there, a
    missing box says nothing. The limit itself is included, because the 32 px
    anchor is the one that matches people of 23 to 32 px. People stay positives.
    """
    rpn, heads = model.rpn, model.roi_heads
    current: list = []

    def ignore(labels, regions, target, threshold: float) -> None:
        if "unknown_up_to" in target:
            side = (regions[:, 2:] - regions[:, :2]).prod(dim=1).sqrt()
            labels[(labels == 0) & (side <= target["unknown_up_to"])] = -1
        doubtful = target.get("doubtful")
        if doubtful is None or not len(doubtful):
            return
        low = torch.maximum(doubtful[:, None, :2], regions[None, :, :2])
        high = torch.minimum(doubtful[:, None, 2:], regions[None, :, 2:])
        shared = (high - low).clamp(min=0).prod(dim=2)
        inside = shared >= INSIDE * (regions[:, 2:] - regions[:, :2]).prod(dim=1)
        near = box_iou(doubtful, regions) >= threshold
        labels[(labels == 0) & (inside | near).any(dim=0)] = -1

    anchor_labels = rpn.assign_targets_to_anchors
    proposal_labels = heads.assign_targets_to_proposals
    samples = heads.select_training_samples

    def assign_anchors(anchors, targets):
        labels, matched = anchor_labels(anchors, targets)
        for found, regions, t in zip(labels, anchors, targets, strict=True):
            threshold = rpn.proposal_matcher.low_threshold
            ignore(found, regions, t, threshold)
        return labels, matched

    def select(proposals, targets):
        current[:] = targets
        return samples(proposals, targets)

    def assign_proposals(proposals, gt_boxes, gt_labels):
        matched, labels = proposal_labels(proposals, gt_boxes, gt_labels)
        for found, regions, t in zip(labels, proposals, current, strict=True):
            ignore(found, regions, t, heads.proposal_matcher.low_threshold)
        return matched, labels

    rpn.assign_targets_to_anchors = assign_anchors
    heads.select_training_samples = select
    heads.assign_targets_to_proposals = assign_proposals


class SelfTrainSet(TiledTrainSet):
    """The labelled tiles, unchanged, then every tile of the unlabelled frames
    that shows a kept box, with its doubtful boxes (clipped to the tile).

    `found` holds each unlabelled frame's (kept, doubtful) boxes in source
    pixels. The records' own boxes are never read. `small_unknown` leaves small
    regions without a kept box out of these tiles' background."""

    def __init__(
        self,
        labelled: TiledTrainSet,
        records: Sequence[dict],
        found: Sequence[tuple[np.ndarray, np.ndarray]],
        small_unknown: bool = False,
    ):
        self.small_unknown = small_unknown
        self.data_root, self.spec = labelled.data_root, labelled.spec
        self.records = labelled.records + list(records)
        self.tiles = list(labelled.tiles)
        self.n_labelled = len(labelled)
        self.doubtful: list[np.ndarray] = []
        frames = zip(records, found, strict=True)
        for r, (record, (kept, doubtful)) in enumerate(frames, len(labelled.records)):
            for tile in tiling.tile_grid(
                *record["size"], self.spec.size, self.spec.overlap
            ):
                local, _ = tiling.boxes_in_tile(kept, tile, self.spec.min_visible)
                if len(local):
                    self.tiles.append((r, tile, local))
                    self.doubtful.append(tiling.boxes_in_tile(doubtful, tile, 0)[0])

    def __getitem__(self, index: int):
        image, target, scale = super().__getitem__(index)
        if index >= self.n_labelled:
            local = self.doubtful[index - self.n_labelled] * self.spec.zoom
            target["doubtful"] = torch.as_tensor(local, dtype=torch.float32)
            if self.small_unknown:
                target["unknown_up_to"] = torch.tensor(SMALL_SIDE * self.spec.zoom)
        return image, target, scale

    def batches(self, batch_size: int, steps: int, seed: int, start: int = 0):
        """`BatchSteps`, with half of each batch from each of the two sets."""
        half, own = batch_size // 2, len(self) - self.n_labelled
        if batch_size % 2:
            raise ValueError(f"batch_size {batch_size} must be even")
        if min(self.n_labelled, own) < half:
            raise ValueError(
                f"{self.n_labelled} labelled and {own} self-labelled tiles; "
                f"a batch needs {half} of each"
            )
        pairs = zip(
            runner.batch_order(self.n_labelled, half, steps, seed, start),
            runner.batch_order(own, half, steps, seed + 1, start),
            strict=True,
        )
        return [a + [self.n_labelled + i for i in b] for a, b in pairs]
