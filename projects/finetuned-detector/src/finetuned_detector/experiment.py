"""Fine-tune an off-the-shelf detector on the same labels as the head (#67).

The supervised baseline: a torchvision detector with COCO weights, trained on
the same fold, camera, label fraction and seed as `train-head`, selected on the
fold's validation split and scored on its test site-day through
`aerial_search.evaluation.detection`. Which frames it sees comes from
`records.select_records`, the function the head uses, and the score is
the same `evaluate_detections`, so the two sit in one table
(`head_table.markdown_compare`).
"""

from __future__ import annotations

import contextlib
import copy
import hashlib
import math
import os
import shutil
import warnings
from collections.abc import Callable, Iterator, Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch
from aerial_search import runner
from aerial_search.data import few_labels, tiling
from aerial_search.data.footage import CHECK_UP_PLACES
from aerial_search.data.records import select_records, subsample
from aerial_search.evaluation import alert_level
from aerial_search.evaluation.detection import (
    DetectionReport,
    Prediction,
)
from aerial_search.evaluation.predictions import (
    PREDICTIONS_FILENAME,
    PredictionLog,
    complete_predictions,
    score_file,
    truths,
)
from torch.utils.data import DataLoader

from finetuned_detector.checkpoints import (
    CHECKPOINT_EVERY,
    Checkpoints,
    _set_rng_state,
    checkpoint_identity,
    weights_id,
)
from finetuned_detector.frames import (
    BatchSteps,
    Frames,
    TiledFrames,
    TiledTrainSet,
    _collate,
)
from finetuned_detector.self_training import (
    LABELLED_PREDICTIONS,
    UNLABELLED_PREDICTIONS,
    VALIDATION_PREDICTIONS,
    SelfTrainSet,
    ignore_doubtful,
    read_labeller,
)

WEIGHTS_FILENAME = "weights.pt"
ARCHITECTURES = (
    "fasterrcnn_mobilenet_v3_large_fpn",
    "fasterrcnn_resnet50_fpn",
    "retinanet_resnet50_fpn",
    "fcos_resnet50_fpn",
    "fasterrcnn_dinov2_small",
)

# The model input of the frozen backbone's cache (docs/detection-head-design.md):
# every image is stretched to this, whatever its source size. "cache" gives the
# baseline the same pixels the head's features were computed from.
CACHE_INPUT = {"rgb": (672, 384), "thermal": (560, 448)}
INPUTS = ("cache", "native", "tiled")
LABELS = ("few", "every", "fewer")  # of the few-labels lists (#441)
# Tiled input (#96): overlapping tiles of the source frame at native resolution,
# each tile the size of the camera's cache input so the model is unchanged.
# The overlap (pixels between neighbouring tiles) is chosen so that most people
# are wholly inside at least one tile: RGB people are 90th percentile 104x146 px
# and thermal 50x76 px in the fold manifests, so 160 and 96 cover them; the
# largest boxes (RGB up to 972 px) cannot fit any overlap and are seen cut.
TILE_OVERLAP = {"rgb": 160, "thermal": 96}
MERGE_IOU = 0.5  # class-agnostic NMS over a stitched frame
# Anchor sizes per feature-pyramid level (default 32 to 512): the smallest
# people are 4 px wide at the head's input size. The number of anchors per
# location must equal the pretrained RPN head's (a mismatch indexes the wrong
# logits without any error): ResNet-50 has five levels with 1 size each (3
# anchors with 3 ratios); MobileNet has three levels (finest stride 32 at
# 672x384 input) with 5 sizes each (15 anchors).
ANCHORS: dict[str, tuple[tuple[int, ...], ...]] = {
    "fasterrcnn_resnet50_fpn": tuple((s,) for s in (8, 16, 32, 64, 128)),
    "fasterrcnn_mobilenet_v3_large_fpn": ((8, 16, 32, 64, 128),) * 3,
    "fasterrcnn_dinov2_small": ((8,), (16,), (32,), (64,), (128,)),
}


@dataclass(frozen=True)
class BaselineRecipe:
    """Everything that defines how the baseline is built, trained and decoded."""

    arch: str = "fasterrcnn_mobilenet_v3_large_fpn"
    input: str = "cache"  # "cache": the head's model input; "native": no resize
    steps: int = 300
    batch_size: int = 8
    optimiser: str = "sgd"  # or "adamw", for DINOv2 (#442)
    learning_rate: float = 0.01
    backbone_learning_rate: float | None = None  # None: the same
    momentum: float = 0.9
    weight_decay: float = 1e-4
    warmup_steps: int = 50
    eval_every: int = 100
    val_frames: int = 100  # validation frames used to pick the step (0: all)
    top_k: int = 100
    score_floor: float = 0.001  # keep low-scoring boxes: AP needs the whole curve
    workers: int = 4
    device: str = "cpu"  # MPS gave a diverged loss (docs/decisions.md)
    # Tiled input only (#96). 0 overlap: the camera's default (TILE_OVERLAP).
    tile_overlap: int = 0
    # Enlarge each tile this many times (#326): a tile covers that much less of
    # the frame, so the model input stays the same size.
    tile_zoom: int = 1
    min_visible: float = 0.5  # train: keep a cut box if this much of it shows
    empty_ratio: float = 1.0  # train: empty tiles per tile with a person
    frame_top_k: int | None = None  # eval: boxes kept per frame; None: top_k

    @property
    def frame_cap(self) -> int:
        """Boxes kept per frame: the untiled `top_k` unless set explicitly."""
        return self.top_k if self.frame_top_k is None else self.frame_top_k


def input_size(camera: str, mode: str) -> tuple[int, int] | None:
    """(width, height) the images are stretched to, or None for native."""
    if mode in ("native", "tiled"):
        return None
    if mode == "cache":
        return CACHE_INPUT[camera]
    raise ValueError(f"input must be one of {INPUTS}, not {mode!r}")


@dataclass(frozen=True)
class TileSpec:
    """How a frame is cut into tiles, and how cut boxes are treated."""

    size: tuple[int, int]  # (width, height) of a tile, source pixels
    overlap: int
    min_visible: float
    empty_ratio: float
    merge_iou: float = MERGE_IOU
    zoom: int = 1  # tiles are enlarged this many times for the model


def tile_spec(camera: str, recipe: BaselineRecipe) -> TileSpec | None:
    """The recipe's tiling, or None when the input is not tiled."""
    if recipe.input != "tiled":
        return None
    width, height = CACHE_INPUT[camera]
    zoom = recipe.tile_zoom
    if zoom < 1 or width % zoom or height % zoom:
        raise ValueError(f"tile_zoom {zoom} must divide {width}x{height}")
    size = (width // zoom, height // zoom)
    overlap = recipe.tile_overlap or TILE_OVERLAP[camera]  # source px: fits a person
    if overlap >= min(size) or (not recipe.tile_overlap and 2 * overlap > min(size)):
        raise ValueError(
            f"overlap {overlap} is too large for {size[0]}x{size[1]} tiles; "
            "set a smaller --tile-overlap"
        )
    return TileSpec(
        size,
        overlap,
        recipe.min_visible,
        recipe.empty_ratio,
        zoom=zoom,
    )


# --- model ----------------------------------------------------------------------


def build_model(
    arch: str,
    *,
    pretrained: bool,
    anchor_sizes: Sequence[Sequence[int]] = (),
    score_floor: float = 0.001,
    top_k: int = 100,
):
    """A torchvision detector with one person class (plus background).

    `pretrained` loads COCO weights and replaces the final classifier; tests
    pass False and load nothing. The internal resize is switched off: images
    are resized by the dataset, so the model never rescales them and its
    boxes come back in the pixels it was given. `anchor_sizes` replaces the
    default anchors (32 to 512 px), which cannot match a person 4 pixels
    wide, with one size per feature level; it is only for Faster R-CNN.
    """
    from torchvision.models import detection

    if arch not in ARCHITECTURES:
        raise ValueError(f"arch must be one of {ARCHITECTURES}, not {arch!r}")
    model: Any
    if arch == "fasterrcnn_dinov2_small":
        from finetuned_detector import dinov2

        model = dinov2.detector(
            pretrained=pretrained,
            anchor_sizes=anchor_sizes or ANCHORS[arch],
            score_floor=score_floor,
            top_k=top_k,
        )
        model.transform.resize = lambda image, target=None: (image, target)  # ty: ignore[invalid-assignment]
        return model
    ctor = getattr(detection, arch)
    kwargs: dict[str, Any] = {}
    if pretrained:
        kwargs["weights"] = "COCO_V1"
    else:
        kwargs["weights"] = None
        kwargs["weights_backbone"] = None
    if arch.startswith("fasterrcnn"):
        model = ctor(
            **kwargs, box_detections_per_img=top_k, box_score_thresh=score_floor
        )
        if anchor_sizes:
            from torchvision.models.detection.anchor_utils import AnchorGenerator

            ratios = ((0.5, 1.0, 2.0),) * len(anchor_sizes)
            generator = AnchorGenerator(tuple(map(tuple, anchor_sizes)), ratios)
            head = model.rpn.head
            if generator.num_anchors_per_location() != [
                head.cls_logits.out_channels
            ] * len(anchor_sizes):
                raise ValueError(
                    f"{arch}: {generator.num_anchors_per_location()} anchors per "
                    "location, but the RPN head predicts "
                    f"{head.cls_logits.out_channels}"
                )
            model.rpn.anchor_generator = generator
        from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

        model.roi_heads.box_predictor = FastRCNNPredictor(
            model.roi_heads.box_predictor.cls_score.in_features, 2
        )
    elif arch == "retinanet_resnet50_fpn":
        model = ctor(**kwargs, detections_per_img=top_k, score_thresh=score_floor)
        from torchvision.models.detection.retinanet import RetinaNetClassificationHead

        old = model.head.classification_head
        model.head.classification_head = RetinaNetClassificationHead(
            old.cls_logits.in_channels, old.num_anchors, 2
        )
    else:
        model = ctor(**kwargs, detections_per_img=top_k, score_thresh=score_floor)
        from torchvision.models.detection.fcos import FCOSClassificationHead

        old = model.head.classification_head
        model.head.classification_head = FCOSClassificationHead(
            old.cls_logits.in_channels, old.num_anchors, 2
        )
    model.transform.resize = lambda image, target=None: (image, target)
    return model


# --- training and scoring ---------------------------------------------------------


def starting_weights(arch: str) -> str:
    """What the model knew before training, for the run's record."""
    if arch != "fasterrcnn_dinov2_small":
        return "torchvision COCO_V1"
    from finetuned_detector import dinov2

    return f"{dinov2.MODEL}@{dinov2.REVISION} (backbone only)"


def build_optimiser(model, recipe: BaselineRecipe) -> torch.optim.Optimizer:
    """The recipe's optimiser, with the backbone at its own learning rate if set."""
    groups: list[dict[str, Any]] = []
    trained = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    if recipe.backbone_learning_rate is None:
        groups.append({"params": [p for _, p in trained]})
    else:
        # DINOv2 itself; the layers that make its four grids are new.
        inner = [p for n, p in trained if n.startswith("backbone.vit.")]
        if not inner:
            raise ValueError("backbone_learning_rate is only for a DINOv2 backbone")
        rest = [p for n, p in trained if not n.startswith("backbone.vit.")]
        groups += [
            {"params": rest},
            {"params": inner, "lr": recipe.backbone_learning_rate},
        ]
    rate, decay = recipe.learning_rate, recipe.weight_decay
    if recipe.arch == "fasterrcnn_dinov2_small" and (
        recipe.optimiser != "adamw"
        or recipe.backbone_learning_rate is None
        or rate == BaselineRecipe.learning_rate
    ):
        raise ValueError(
            "DINOv2 needs --optimiser adamw, --learning-rate and "
            "--backbone-learning-rate: the defaults are the small detector's"
        )
    if recipe.optimiser == "sgd":
        return torch.optim.SGD(
            groups, lr=rate, momentum=recipe.momentum, weight_decay=decay
        )
    if recipe.optimiser == "adamw":
        return torch.optim.AdamW(groups, lr=rate, weight_decay=decay)
    raise ValueError(f"optimiser must be sgd or adamw, not {recipe.optimiser!r}")


def _lr_factor(step: int, recipe: BaselineRecipe) -> float:
    if step <= recipe.warmup_steps:
        return step / recipe.warmup_steps
    progress = (step - recipe.warmup_steps) / max(recipe.steps - recipe.warmup_steps, 1)
    return 0.5 * (1 + math.cos(math.pi * min(progress, 1.0)))


def use_deterministic_gpu(device: torch.device) -> None:
    """Make CUDA training repeatable (#341; PyTorch's reproducibility notes).
    No effect on the CPU. `warn_only`: an operation without a deterministic
    version warns instead of failing, so the run still ends."""
    if device.type != "cuda":
        return
    # cuBLAS reads this when its first handle is created.
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    # Deterministic roi_align backward allocates blocks of changing size; the
    # default allocator fragmented and ran out of memory at batch 8 (#351).
    # Read when CUDA first allocates. A setting under the old name is kept.
    if "PYTORCH_CUDA_ALLOC_CONF" not in os.environ:
        os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)


@contextlib.contextmanager
def nondeterministic_inference():
    """Deterministic algorithms off while the model only predicts. With them
    on, torchvision's `roi_align` takes a slow Python path on CUDA; its forward
    pass is deterministic, only its backward pass is not (#341)."""
    enabled = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    torch.use_deterministic_algorithms(False)
    try:
        yield
    finally:
        torch.use_deterministic_algorithms(enabled, warn_only=warn_only)


def total_loss(model, images, targets) -> torch.Tensor:
    """The sum of the detector's training losses on one batch.

    When no image has a box and the RPN proposes nothing above its score
    threshold, Faster R-CNN's second stage has no samples and its losses are
    0/0. They count as 0 then, so the step uses the RPN losses alone. Broken
    weights can also leave no samples, so the weights must be finite. A NaN or
    infinity from any other cause is kept, so a diverged run still stops.
    """
    samples: list[int] = []
    hook = None
    if hasattr(model, "roi_heads"):  # Faster R-CNN; the others have one stage
        hook = model.roi_heads.box_predictor.register_forward_pre_hook(
            lambda _, args: samples.append(len(args[0]))
        )
    try:
        losses = model(images, targets)
    finally:
        if hook is not None:
            hook.remove()
    if samples == [0] and all(p.isfinite().all() for p in model.parameters()):
        for name in ("loss_classifier", "loss_box_reg"):
            losses[name] = losses[name].nan_to_num(nan=0.0)
    return cast(torch.Tensor, sum(losses.values()))


def train_baseline(
    model,
    frames: Frames | TiledTrainSet,
    recipe: BaselineRecipe,
    *,
    device: torch.device,
    validate: Callable[[], float] | None = None,
    seed: int = 0,
    checkpoints: Checkpoints | None = None,
) -> dict[str, Any]:
    """SGD with momentum, linear warm-up and cosine decay for `recipe.steps`.

    Batches follow `BatchSteps`. Every `eval_every` steps (and at the end)
    `validate` scores the model; the best-scoring weights are restored at the
    end (the earlier step wins a tie; NaN never wins).

    With `checkpoints`, the state is saved every `checkpoints.every` steps and,
    with the selected weights, once training ends. A loaded state
    (`checkpoints.state`) is continued: weights, optimiser, schedule, history,
    best weights, RNG and batch position, so the result equals an
    uninterrupted run's. A state saved after training only restores weights.
    """
    state = checkpoints.state if checkpoints else None
    use_deterministic_gpu(device)
    if checkpoints:
        checkpoints.device = device
    model.to(device)
    if state is not None and state["phase"] == "trained":
        model.load_state_dict(state["model"])
        return state["history"]
    optimiser = build_optimiser(model, recipe)
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimiser, lambda s: _lr_factor(s + 1, recipe)
    )
    start = state["step"] if state is not None else 0
    sampler = (
        frames.batches(recipe.batch_size, recipe.steps, seed, start)
        if isinstance(frames, SelfTrainSet)
        else BatchSteps(len(frames), recipe.batch_size, recipe.steps, seed, start)
    )
    loader = DataLoader(
        frames,
        batch_sampler=sampler,
        num_workers=recipe.workers,
        collate_fn=_collate,
        persistent_workers=recipe.workers > 0,
    )
    # Creating the iterator draws the loader's base seed from the global torch
    # RNG. An uninterrupted run draws it here at step 0, so a resumed run draws
    # it first and then restores the RNG saved at its step.
    batches = iter(loader)
    selection = runner.Selection()
    if state is not None:
        model.load_state_dict(state["model"])
        optimiser.load_state_dict(state["optimiser"])
        schedule.load_state_dict(state["schedule"])
        selection = runner.Selection(
            state["history"], state["best"], state["best_state"]
        )
        _set_rng_state(state["rng"], device)

    def step(number: int, batch) -> float:
        images, targets, _ = batch
        model.train()
        images = [im.to(device) for im in images]
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
        loss = total_loss(model, images, targets)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"loss {loss.item()} at step {number}")
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()
        schedule.step()
        return float(loss.item())

    def save(number: int, selection: runner.Selection) -> None:
        if checkpoints and number % checkpoints.every == 0 and number < recipe.steps:
            checkpoints.save(
                phase="training",
                step=number,
                model=model.state_dict(),
                optimiser=optimiser.state_dict(),
                schedule=schedule.state_dict(),
                history=selection.history,
                best=selection.best,
                best_state=selection.state,
            )

    history = runner.train_best_step(
        batches,
        step,
        steps=recipe.steps,
        eval_every=recipe.eval_every,
        validate=validate,
        snapshot=lambda: copy.deepcopy(model.state_dict()),
        restore=model.load_state_dict,
        selection=selection,
        start=start,
        after_step=save,
    ).history
    if checkpoints:
        checkpoints.save(
            phase="trained",
            step=recipe.steps,
            model=model.state_dict(),
            history=history,
        )
    return history


def iter_predictions_tiled(
    model,
    frames: TiledFrames,
    device: torch.device,
    *,
    batch_size: int = 8,
    workers: int = 0,
    frame_top_k: int = 100,
    only: Sequence[int] | None = None,
) -> Iterator[Prediction]:
    """Detections per whole frame, one frame at a time: each tile's boxes
    moved to source pixels, then duplicates from the overlaps merged by
    class-agnostic NMS, then the best `frame_top_k` kept. `only` limits it
    to those frame indices."""
    model.to(device).eval()
    indices = list(range(len(frames))) if only is None else list(only)
    loader = DataLoader(
        frames,
        batch_sampler=[[i] for i in indices],
        num_workers=workers,
        collate_fn=_collate,
    )
    for n, ((tiles,), (grid,)) in zip(indices, loader, strict=True):
        boxes, scores = [], []
        with torch.no_grad(), nondeterministic_inference():
            for i in range(0, len(tiles), batch_size):
                outputs = model([t.to(device) for t in tiles[i : i + batch_size]])
                for o, tile in zip(outputs, grid[i : i + batch_size], strict=True):
                    local = o["boxes"].cpu().numpy().astype(np.float64)
                    boxes.append(tiling.to_source(local / frames.spec.zoom, tile))
                    scores.append(o["scores"].cpu().numpy().astype(np.float64))
        merged, merged_scores = tiling.merge_detections(
            np.concatenate(boxes), np.concatenate(scores), frames.spec.merge_iou
        )
        merged, merged_scores = merged[:frame_top_k], merged_scores[:frame_top_k]
        yield Prediction(str(frames.records[n]["image"]), merged, merged_scores)


def iter_predictions(
    model,
    frames: Frames | TiledFrames,
    device: torch.device,
    *,
    batch_size: int = 8,
    workers: int = 0,
    frame_top_k: int = 100,
    skip: Callable[[int], bool] | None = None,
) -> Iterator[Prediction]:
    """Detections in source pixels (the dataset's scale undone), frame by
    frame in the dataset's order, so a caller can keep each as it comes.

    `skip(i)` true leaves frame i out. Untiled frames are batched as in a
    full pass (consecutive runs of `batch_size`): a batch whose frames are
    all skipped is not run, and a partly skipped one is run whole, so every
    frame's boxes come from the same batch as in an uninterrupted pass."""
    if isinstance(frames, TiledFrames):
        yield from iter_predictions_tiled(
            model,
            frames,
            device,
            batch_size=batch_size,
            workers=workers,
            frame_top_k=frame_top_k,
            only=[i for i in range(len(frames)) if not (skip and skip(i))],
        )
        return
    model.to(device).eval()
    batches = [
        list(range(i, min(i + batch_size, len(frames))))
        for i in range(0, len(frames), batch_size)
    ]
    if skip is not None:
        batches = [b for b in batches if not all(skip(i) for i in b)]
    loader = DataLoader(
        frames, batch_sampler=batches, num_workers=workers, collate_fn=_collate
    )
    for batch, (images, _, scales) in zip(batches, loader, strict=True):
        with torch.no_grad(), nondeterministic_inference():
            outputs = model([im.to(device) for im in images])
        for n, o, scale in zip(batch, outputs, scales, strict=True):
            if skip is not None and skip(n):
                continue
            boxes = o["boxes"].cpu().numpy().astype(np.float64)
            boxes = boxes / np.tile(scale.numpy().astype(np.float64), 2)
            width, height = frames.records[n]["size"]
            boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, width)
            boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, height)
            yield Prediction(
                str(frames.records[n]["image"]),
                boxes,
                o["scores"].cpu().numpy().astype(np.float64),
            )


def predict_tiled(model, frames: TiledFrames, device: torch.device, **kwargs):
    """All of `iter_predictions_tiled` as a list."""
    return list(iter_predictions_tiled(model, frames, device, **kwargs))


def predict(
    model, frames: Frames | TiledFrames, device: torch.device, **kwargs
) -> list[Prediction]:
    """All of `iter_predictions` as a list."""
    return list(iter_predictions(model, frames, device, **kwargs))


def predict_to_file(
    model,
    frames: Frames | TiledFrames,
    device: torch.device,
    log: PredictionLog,
    *,
    workers: int = 0,
    frame_top_k: int = 100,
    after_first: Callable[[], None] | None = None,
) -> int:
    """Predict the frames not yet in `log`, appending each as it is made.

    `after_first` is called once, after the first frame of this pass is
    appended. Returns how many frames were already there (a resumed test
    pass)."""
    done = [str(r["image"]) in log.done for r in frames.records]
    if not all(done):
        for prediction in iter_predictions(
            model,
            frames,
            device,
            workers=workers,
            frame_top_k=frame_top_k,
            skip=done.__getitem__,
        ):
            log.append(prediction)
            if after_first is not None:
                after_first()
                after_first = None
    return sum(done)


def evaluate(
    model,
    frames: Frames | TiledFrames,
    device: torch.device,
    *,
    workers: int = 0,
    frame_top_k: int = 100,
) -> DetectionReport:
    """Score on a split with the same module and camera/flight grouping as the head."""
    predictions = predict(
        model, frames, device, workers=workers, frame_top_k=frame_top_k
    )
    return runner.score(frames.records, predictions)


# --- one run ----------------------------------------------------------------------


def default_run_name(
    recipe: BaselineRecipe,
    camera: str,
    fold: str,
    percent: int | None,
    seed: int,
    labels: str | None = None,
):
    zoom = f"-x{recipe.tile_zoom}" if recipe.tile_zoom != 1 else ""
    prefix = f"detection-baseline/{recipe.arch}-{recipe.input}{zoom}"
    if percent is None:
        return f"{prefix}/{camera}-{fold}-{labels}-{recipe.steps}steps-seed{seed}"
    return runner.run_name(prefix, camera, fold, percent, seed)


def few_label_records(
    root: Path, camera: str, place: str, seed: int, labels: str
) -> tuple[dict[str, Path], dict[str, list[dict]]]:
    """The pinned files and records of one round of the few-labels test (#441).

    "fewer" is every second picture of the "few" draw: half the labels, and the same
    tuning and test pictures."""
    if labels not in LABELS or place not in CHECK_UP_PLACES:
        raise ValueError(f"no round tests {place!r} with {labels!r} labels")
    every = labels == "every"
    records = few_labels.load_lists(root, camera, place, seed, every_label=every)
    if labels == "fewer":
        records["train"] = records["train"][::2]
    files = {
        "train": "train_all" if every else f"train_draw{seed}",
        "validation": f"validation_draw{seed}",
        "test": "test",
    }
    return {r: root / camera / place / f"{f}.jsonl" for r, f in files.items()}, records


def run_baseline(
    *,
    manifests: Path,
    data_root: Path,
    fold: str,
    camera: str,
    percent: int | None = None,
    seed: int,
    recipe: BaselineRecipe,
    scratch: bool,
    run_name: str | None,
    device: torch.device,
    repo: Path | None = None,
    argv: list[str] | None = None,
    limit_frames: int = 0,
    limit_test_frames: int = 0,
    checkpoint_dir: Path | None = None,
    checkpoint_every: int = CHECKPOINT_EVERY,
    label_unlabelled: bool = False,
    labels_from: Path | None = None,
    small_unknown: bool = False,
    box_labelled: bool = False,
    labels: str | None = None,
    studied: Path | None = None,
) -> dict[str, Any]:
    """One run: fine-tune at `percent`, select on validation, score on test.

    `labels` ("few", "every" or "fewer") reads the pinned few-label lists under
    `manifests` in place of a fold at `percent`: `fold` is then the check-up
    place, and `seed` also picks the draw. Boxes made by another model are
    refused. The final weights' boxes on the tuning pictures are written too,
    so that an alert level can be fixed there. The weights are kept in `weights.pt`.

    `studied` is the folder of a study run (`tools/study_dinov2.py`) of this camera and
    seed: DINOv2 then starts from its weights, and the record names them.

    `limit_frames` (scratch only) keeps that many frames of each split, for a
    timing or pipeline check. `limit_test_frames` (scratch only) samples the
    test split alone, so a pilot trains on the full label share. Writes `run.json`, `detection_metrics.json`
    (test), `training.json` and the test predictions file into the run
    directory.

    `label_unlabelled` (below 100%) also writes the final weights' boxes on the
    validation frames and on the training frames whose labels `percent` leaves
    out. Those frames reach the model without their boxes.

    `box_labelled` writes the final weights' boxes on the validation frames and
    on the training frames, for a second model to score again (milestone 06).

    `labels_from` is a `label_unlabelled` run's directory: training then also uses its boxes
    on those frames (`self_training`), half of each batch. `small_unknown`
    then does not teach their small regions without a box as background.

    Checkpoints and the test predictions as they are made go to
    `checkpoint_dir` (default: `checkpoints/` in the run directory). If it
    holds a previous attempt of the same run (config, seed, commit, scratch
    and manifests all equal), that attempt is continued; any difference is
    refused with `CheckpointError` before a run directory is created. The run
    directory itself is always new: a resumed run has its own, whose
    `run.json` records `resumed_from_step` and `resumes`.
    """
    from aerial_search import run as run_module

    if limit_frames and not scratch:
        raise ValueError("limit_frames needs a scratch run")
    if limit_test_frames and not scratch:
        raise ValueError("limit_test_frames needs a scratch run")
    if limit_frames and limit_test_frames:
        raise ValueError("give limit_frames or limit_test_frames, not both")
    if (labels is None) == (percent is None):
        raise ValueError("give either percent or labels")
    uses_unlabelled = label_unlabelled or labels_from is not None
    if labels and (uses_unlabelled or box_labelled or small_unknown):
        raise ValueError("the few-label lists take no boxes from another model")
    if uses_unlabelled and percent == 100:
        raise ValueError("unlabelled frames need a percent below 100")
    if labels_from is not None and not (
        recipe.input == "tiled" and recipe.arch.startswith("fasterrcnn")
    ):
        raise ValueError("labels_from needs tiled input and Faster R-CNN")
    if small_unknown and labels_from is None:
        raise ValueError("small_unknown needs labels_from")
    if device.type not in ("cpu", "cuda"):
        if not scratch:
            raise ValueError(
                f"a normal run must use the cpu or cuda, not {device.type}: "
                "Faster R-CNN on MPS diverged (loss 7e7) and hung"
            )
        warnings.warn(f"{device.type} is unreliable for this baseline", stacklevel=2)
    recipe = replace(recipe, device=device.type)
    if labels:
        paths, records = few_label_records(manifests, camera, fold, seed, labels)
    else:
        assert percent is not None
        paths, records = select_records(manifests, fold, camera, percent)
    used_clips = sorted({r["collection_id"] for rs in records.values() for r in rs})
    if uses_unlabelled:
        full_paths, full = select_records(manifests, fold, camera, 100)
        labelled = {r["image"] for r in records["train"]}
        if labelled - {r["image"] for r in full["train"]}:
            raise ValueError(f"{paths['train']} has frames not in the 100% manifest")
        paths["unlabelled"] = full_paths["train"]
        records["unlabelled"] = [
            {**r, "boxes": []} for r in full["train"] if r["image"] not in labelled
        ]
    if limit_frames:
        records = {r: subsample(rs, limit_frames) for r, rs in records.items()}
    if limit_test_frames:
        records["test"] = subsample(records["test"], limit_test_frames)
    size = input_size(camera, recipe.input)
    spec = tile_spec(camera, recipe)
    config = {
        "method": f"baseline:{recipe.arch}@{recipe.input}",
        "camera": camera,
        "fold": fold,
        "percent": percent,
        "recipe": asdict(recipe),
        "input_size": size,
        "tiling": asdict(spec) if spec else None,
        "weights": starting_weights(recipe.arch),
        "images": {role: len(rs) for role, rs in records.items()},
        "limit_frames": limit_frames,
    }
    if limit_test_frames:
        config["limit_test_frames"] = limit_test_frames
    if label_unlabelled:
        config["label_unlabelled"] = True
    if box_labelled:
        config["box_labelled"] = True
    if labels:
        config["labels"] = labels
    if studied is not None:
        if recipe.arch != "fasterrcnn_dinov2_small" or not labels:
            raise ValueError("studied needs a DINOv2 detector and labels")
        from finetuned_detector.dinov2 import read_study

        config["studied"] = read_study(studied, camera, seed, scratch=scratch)
    commit = run_module.code_state(scratch=scratch, repo=repo)["commit"]
    hashes = {
        role: hashlib.sha256(path.read_bytes()).hexdigest()
        for role, path in paths.items()
    }
    found: list = []  # the labeller's boxes per unlabelled frame
    used: dict[str, Any] = {}  # and the record of them
    if labels_from is not None:
        shared = ("camera", "fold", "percent", "tiling", "limit_frames")
        student = {key: config[key] for key in shared}
        student |= {"seed": seed, "commit": commit, "scratch": scratch}
        student["inputs"] = {path.name: hashes[role] for role, path in paths.items()}
        found, used = read_labeller(
            labels_from, student, records["validation"], records["unlabelled"]
        )
        config["labels_from"] = dict(used)  # a resume needs the same boxes
        if small_unknown:
            config["small_unknown"] = True
    identity = checkpoint_identity(
        config,
        seed,
        commit,
        scratch=scratch,
        inputs=hashes,
    )
    # Before the run is opened: run.json records the flags at that point.
    use_deterministic_gpu(device)
    checkpoints: Checkpoints | None = None
    state = None
    if checkpoint_dir is not None:
        checkpoints = Checkpoints(checkpoint_dir, identity, checkpoint_every)
        checkpoints.lock()  # held until this function returns or raises
    try:
        if checkpoints is not None:
            state = checkpoints.load()  # refuses another run's before anything
        with runner.experiment_run(
            run_name or default_run_name(recipe, camera, fold, percent, seed, labels),
            config,
            seed,
            device=str(device),
            scratch=scratch,
            argv=argv,
            repo=repo,
            inputs=list(paths.values()),
            fold=fold,
            view=camera,
            manifests=manifests,
            data_root=data_root,
            directories=used_clips if labels else None,
        ) as directory:
            if checkpoints is None:
                checkpoints = Checkpoints(
                    directory / "checkpoints", identity, checkpoint_every
                )
                checkpoints.lock()
            earlier = checkpoints.start_attempt(directory.name)
            log = PredictionLog(checkpoints.predictions)
            run_module.update_run(
                directory,
                checkpoint={
                    "directory": str(checkpoints.directory),
                    "every": checkpoints.every,
                },
                resumed_from_step=state["step"] if state else None,
                resumes=len(earlier),
                previous_attempts=earlier,
                resumed_predictions=len(log.done),
            )
            torch.manual_seed(seed)
            model = build_model(
                recipe.arch,
                pretrained=True,
                anchor_sizes=ANCHORS.get(recipe.arch, ()),
                score_floor=recipe.score_floor,
                top_k=recipe.top_k,
            )
            if studied is not None:
                model.backbone.load_study(studied)
            val_records = subsample(records["validation"], recipe.val_frames)
            if labels and len(val_records) < len(records["validation"]):
                # The alert level is set on these pictures, so none may be left out.
                raise ValueError("a few-label run needs every tuning picture")
            train: Frames | TiledTrainSet
            if spec is None:
                train = Frames(records["train"], data_root, size)
                val = Frames(val_records, data_root, size)
                test = Frames(records["test"], data_root, size)
            else:
                train = TiledTrainSet(records["train"], data_root, spec, seed)
                val = TiledFrames(val_records, data_root, spec)
                test = TiledFrames(records["test"], data_root, spec)
            fitted = train
            if labels_from is not None:
                assert isinstance(train, TiledTrainSet)
                ignore_doubtful(model)
                fitted = SelfTrainSet(
                    train, records["unlabelled"], found, small_unknown
                )
                used["labeller"] = str(labels_from)
                used["tiles"] = len(fitted) - len(train)
                run_module.update_run(directory, self_labels=used)

            def validate() -> float:
                report = evaluate(
                    model,
                    val,
                    device,
                    workers=recipe.workers,
                    frame_top_k=recipe.frame_cap,
                )
                return report.overall.ap_iou25

            history = train_baseline(
                model,
                fitted,
                recipe,
                device=device,
                validate=validate,
                seed=seed,
                checkpoints=checkpoints,
            )
            if checkpoints.model_id is None:  # no trained checkpoint was saved
                checkpoints.model_id = weights_id(model.state_dict())
            log.bind(checkpoints.model_id)
            run_module.update_run(directory, model_id=checkpoints.model_id)
            predict_to_file(
                model,
                test,
                device,
                log,
                workers=recipe.workers,
                frame_top_k=recipe.frame_cap,
                after_first=checkpoints.rewrite if checkpoint_dir else None,
            )
            # Scored from the file, so `aerial-search rescore` gives these numbers.
            predictions = directory / PREDICTIONS_FILENAME
            if checkpoints.predictions.resolve() != predictions.resolve():
                shutil.copyfile(checkpoints.predictions, predictions)
            report = score_file(predictions, records["test"])
            report.write_json(directory)
            if label_unlabelled or box_labelled or labels:

                def whole(rows: list[dict]) -> Frames | TiledFrames:
                    if spec is None:
                        return Frames(rows, data_root, size)
                    return TiledFrames(rows, data_root, spec)

                extras = {VALIDATION_PREDICTIONS: val}
                if label_unlabelled:
                    extras[UNLABELLED_PREDICTIONS] = whole(records["unlabelled"])
                if box_labelled:
                    extras[LABELLED_PREDICTIONS] = whole(records["train"])
                for name, frames in extras.items():
                    extra = PredictionLog(directory / name)
                    extra.bind(checkpoints.model_id)
                    predict_to_file(
                        model,
                        frames,
                        device,
                        extra,
                        workers=recipe.workers,
                        frame_top_k=recipe.frame_cap,
                    )
            if labels:
                tuning = (records["validation"], directory / VALIDATION_PREDICTIONS)
                test_set = (records["test"], predictions)
                alert_level.write_json(
                    alert_level.both_levels(
                        *(
                            (truths(rows), list(complete_predictions(p, rows).values()))
                            for rows, p in (tuning, test_set)
                        )
                    ),
                    directory,
                )
            history["validation_frames"] = len(val)
            if labels_from is not None:
                history["self_labels"] = used
            if isinstance(train, TiledTrainSet):
                history["train_tiles"] = len(train)
                history["train_tile_candidates"] = train.n_candidates
                history["train_boxes"] = train.n_boxes
                history["train_boxes_unlabelled"] = train.n_unlabelled_boxes
            history["test_predictions_tied"] = report.overall.n_predictions_tied
            runner.write_training(directory, history)
            if labels:  # the tool and later milestones use them
                torch.save(model.state_dict(), directory / WEIGHTS_FILENAME)
            if checkpoint_dir is None:
                # Only a stopped run needs it, and it is up to 0.5 GB; the
                # predictions file stays as the evidence. An explicit
                # directory (SageMaker's) is left to whoever manages it.
                checkpoints.path.unlink(missing_ok=True)
    finally:
        if checkpoints is not None:
            checkpoints.unlock()
    return {
        "run": str(directory),
        "best_step": history["best_step"],
        "test": report.overall.to_dict(),
        "by_size": {k: m.to_dict() for k, m in report.by_size.items()},
    }
