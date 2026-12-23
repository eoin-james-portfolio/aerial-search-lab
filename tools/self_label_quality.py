"""Compare a detector's boxes on unlabelled training frames with the hidden labels.

    uv run python tools/self_label_quality.py <run_dir>... [--out quality.json]

Takes runs made with `train-baseline --label-unlabelled` (milestone 05, step 2).
The score cutoff is chosen on the validation frames alone; the test split is
never read.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from aerial_search.data.folds import VALIDATION, train_file
from aerial_search.data.records import load_split, record_boxes, subsample
from aerial_search.evaluation.detection import PRIMARY_IOU, SIZE_BUCKETS
from aerial_search.evaluation.predictions import complete_predictions
from finetuned_detector.experiment import (
    UNLABELLED_PREDICTIONS,
    VALIDATION_PREDICTIONS,
)
from torchvision.ops import box_iou

TARGET = 0.9  # share of kept validation boxes that must be right
MIN_BOXES = 20
FIXED = (0.5, 0.7, 0.9)
COLUMNS = ("boxes", "precision", "recall", "recall_under_32px", "recall_32px_up")
LARGE = SIZE_BUCKETS["medium_plus"][0]  # sqrt(area), px: the scorer's 32 px edge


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


def ratio(a, b) -> float | None:
    return float(a / b) if b else None


def match_all(path: Path, records: list[dict]) -> list[dict]:
    """Per frame: scores, the matched person of each box, and the people."""
    found = complete_predictions(path, records)
    frames = []
    for r in records:
        prediction, truth = found[str(r["image"])], record_boxes(r)
        scores = np.asarray(prediction.scores)
        person = match_frame(prediction.boxes, scores, truth)
        size = np.sqrt(np.prod(truth[:, 2:] - truth[:, :2], axis=1))
        clip = r["collection_id"]
        frames.append({"scores": scores, "person": person, "size": size, "clip": clip})
    return frames


def measure(frames: list[dict], cutoff: float) -> dict:
    """Precision and recall of the boxes scoring at least `cutoff`."""
    kept = [f["person"][f["scores"] >= cutoff] for f in frames]
    boxes = sum(len(k) for k in kept)
    right = sum(int((k >= 0).sum()) for k in kept)
    people = sum(len(f["size"]) for f in frames)
    out = {
        "boxes": boxes,
        "right": right,
        "precision": ratio(right, boxes),
        "people": people,
        "recall": ratio(right, people),
    }
    for name, large in (("recall_under_32px", False), ("recall_32px_up", True)):
        wanted = [(f["size"] >= LARGE) == large for f in frames]
        hit = sum(int(w[k[k >= 0]].sum()) for w, k in zip(wanted, kept, strict=True))
        out[name] = ratio(hit, sum(int(w.sum()) for w in wanted))
    empty = [k for f, k in zip(frames, kept, strict=True) if not len(f["size"])]
    out["empty_frames_boxed"] = ratio(sum(len(k) > 0 for k in empty), len(empty))
    return out


def assess(run_dir: Path, manifests: Path) -> dict:
    run = json.loads((run_dir / "run.json").read_text())
    config = run["config"]
    if not config.get("label_unlabelled"):
        raise ValueError(f"{run_dir} was not made with --label-unlabelled")

    def load(name: str, role: str) -> list[dict]:
        (entry,) = [i for i in run["inputs"] if Path(i["path"]).name == name]
        path = Path(entry["path"])
        if not path.exists():  # a run made on another machine
            path = manifests / "folds" / Path(*path.parts[-3:])
        if hashlib.sha256(path.read_bytes()).hexdigest() != entry["sha256"]:
            raise ValueError(f"{path} changed since the run")
        return load_split(path, fold=config["fold"], role=role)

    limit = config["limit_frames"]
    train = load(train_file(config["percent"]), "train")
    labelled = {r["image"] for r in train}
    everything = load(train_file(100), "train")
    unlabelled = [r for r in everything if r["image"] not in labelled]
    validation = subsample(load(VALIDATION, "validation"), limit)
    validation = subsample(validation, config["recipe"]["val_frames"])
    val = match_all(run_dir / VALIDATION_PREDICTIONS, validation)
    cutoff, met = choose_cutoff(
        np.concatenate([f["scores"] for f in val]),
        np.concatenate([f["person"] >= 0 for f in val]),
    )
    frames = match_all(run_dir / UNLABELLED_PREDICTIONS, subsample(unlabelled, limit))
    trained = subsample(train, limit)
    clips = {r["collection_id"] for r in trained}
    result = measure(frames, cutoff)
    n_labelled_boxes = sum(len(r["boxes"]) for r in trained)
    return {
        "run": str(run_dir),
        "cutoff": cutoff,
        "target_met": met,
        "validation": measure(val, cutoff),
        "unlabelled": result,
        "labelled_clips": measure([f for f in frames if f["clip"] in clips], cutoff),
        "other_clips": measure([f for f in frames if f["clip"] not in clips], cutoff),
        "right_per_labelled_box": ratio(result["right"], n_labelled_boxes),
        "fixed": {str(c): measure(frames, c) for c in FIXED},
    }


def show(value) -> str:
    return "-" if value is None else f"{value:.3f}".removesuffix(".000")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dirs", nargs="+", type=Path)
    parser.add_argument(
        "--manifests", type=Path, default=Path("data/manifests/wisard-full")
    )
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    runs = [assess(d, args.manifests) for d in args.run_dirs]
    for r in runs:
        print(f"{r['run']}: cutoff {r['cutoff']:.3f}, target met {r['target_met']}")
        empty = show(r["unlabelled"]["empty_frames_boxed"])
        per_box = show(r["right_per_labelled_box"])
        print(f"  empty frames boxed {empty}, right per labelled box {per_box}")
        rows = {"all": r["unlabelled"], "labelled clips": r["labelled_clips"]}
        rows["other clips"] = r["other_clips"]
        rows |= {f"at {c}": m for c, m in r["fixed"].items()}
        print(" " * 15 + "".join(f"{c:>19}" for c in COLUMNS))
        for name, m in rows.items():
            print(f"{name:<15}" + "".join(f"{show(m[c]):>19}" for c in COLUMNS))
    if args.out:
        args.out.write_text(json.dumps(runs, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
