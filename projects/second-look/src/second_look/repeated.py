"""The most repeated wrong objects of a fold, the same for all seeds and both arms:
1. Take each seed's wrong boxes in arm 0 that score above its cutoff for 0.1 false
   alarms per image. A box is wrong if it matches no person at IoU 0.25.
2. Pool the three seeds. In each frame, boxes that overlap by IoU over 0.3 become
   one: the best scoring.
3. Go through each clip in frame order. A box joins the track whose last box it
   overlaps most, if that IoU is at least 0.3 and at most 5 frames lie between;
   otherwise it starts a track.
4. The three tracks with the most frames are the objects; the earlier one wins a tie.
   Three, because one moving object can break into several tracks.
Then every box, in both arms, that overlaps a track's box in the same frame by IoU
at least 0.3 is dropped, and the gain is computed again.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from aerial_search.data.records import record_boxes
from aerial_search.data.tiling import merge_detections
from aerial_search.evaluation.detection import Prediction
from finetuned_detector.self_training import match_frame

from second_look.crops import overlaps

BUDGET = 0.1  # false alarms per image
TRACKS = 3  # dropped in each fold
SAME_OBJECT = 0.3  # IoU
GAP = 6  # frame numbers from a track's last box to its next: 5 frames between


type Track = list[tuple[dict, np.ndarray]]  # a frame's record and the box in it


def confident_false_alarms(
    records: Sequence[dict], predictions: Sequence[Prediction]
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Each frame's wrong boxes and their scores, above the cutoff for `BUDGET`."""
    wrong = []
    for record, p in zip(records, predictions, strict=True):
        boxes, scores = np.asarray(p.boxes), np.asarray(p.scores)
        alone = match_frame(boxes, scores, record_boxes(record)) < 0
        wrong.append((boxes[alone], scores[alone]))
    ranked = np.sort(np.concatenate([scores for _, scores in wrong]))[::-1]
    allowed = int((np.arange(1, len(ranked) + 1) / len(records) <= BUDGET).sum())
    # The first one too many sets the cutoff; its equals go with it.
    cutoff = ranked[allowed] if allowed < len(ranked) else -np.inf
    return [
        (boxes[scores > cutoff], scores[scores > cutoff]) for boxes, scores in wrong
    ]


def most_repeated(
    records: Sequence[dict], alarms: Sequence[Sequence[tuple[np.ndarray, np.ndarray]]]
) -> list[Track]:
    """The longest tracks, from each seed's boxes and scores per frame."""
    tracks: list[Track] = []
    order = sorted(
        range(len(records)),
        key=lambda i: (records[i]["collection_id"], records[i]["frame"]),
    )
    for i in order:
        record = records[i]
        boxes, _ = merge_detections(
            np.concatenate([seed[i][0] for seed in alarms]),
            np.concatenate([seed[i][1] for seed in alarms]),
            SAME_OBJECT,
        )
        near = [
            t
            for t in tracks
            if t[-1][0]["collection_id"] == record["collection_id"]
            and record["frame"] - t[-1][0]["frame"] <= GAP
        ]
        for box in boxes:  # best score first; a track takes one box per frame
            iou = overlaps(
                box[None], np.array([t[-1][1] for t in near]).reshape(-1, 4)
            )[0][0]
            if len(near) and iou.max() >= SAME_OBJECT:
                near.pop(int(iou.argmax())).append((record, box))
            else:
                tracks.append([(record, box)])
    return sorted(tracks, key=len, reverse=True)[:TRACKS]


def without(
    predictions: Sequence[Prediction], tracks: Sequence[Track]
) -> list[Prediction]:
    places: dict[str, list[np.ndarray]] = {}
    for record, box in (place for track in tracks for place in track):
        places.setdefault(str(record["image"]), []).append(box)
    out = []
    for p in predictions:
        if p.image_id in places:
            boxes, scores = np.asarray(p.boxes), np.asarray(p.scores)
            iou, _ = overlaps(boxes, np.array(places[p.image_id]))
            keep = iou.max(axis=1) < SAME_OBJECT
            p = Prediction(p.image_id, boxes[keep], scores[keep])
        out.append(p)
    return out
