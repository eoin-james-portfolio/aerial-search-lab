"""Mark the people in a drone clip: a clip goes in, the marked clip comes out (#441).

The clip is a video file or a folder of pictures. A video is read at the rate the
model learned from, `PICTURES_PER_SECOND`, and the marked clip keeps its timing.
Marks below the alert level, which was fixed on the run's tuning pictures, are not shown.
"""

from __future__ import annotations

import csv
import json
import re
import tempfile
import time
from collections.abc import Iterator
from fractions import Fraction
from pathlib import Path
from typing import Any

import av
import numpy as np
import torch
from aerial_search.evaluation.alert_level import (
    FILENAME as LEVELS_FILENAME,
)
from aerial_search.evaluation.alert_level import (
    PICTURES_PER_SECOND,
)
from PIL import Image, ImageDraw, ImageOps

from finetuned_detector import experiment

SUFFIXES = {".jpg", ".jpeg", ".png"}
MARK = (255, 60, 40)
# Candidate boxes checked in each tile. Scoring checks 1,000, which is most of the small
# detector's work; 300 gave the same marks (milestones/few-labels/03-swap-in-dinov2.md).
CANDIDATES = 300
MAX_WIDTH = 1920  # of the marked video; the model still sees every pixel


def load_run(run_dir: Path, false_alarms: str) -> tuple[Any, dict, float]:
    """A few-label run's detector, its config, and its alert level."""
    config = json.loads((run_dir / "run.json").read_text())["config"]
    recipe = config["recipe"]
    if recipe["input"] != "tiled":
        raise ValueError("only a detector trained on tiles can mark a clip")
    levels = json.loads((run_dir / LEVELS_FILENAME).read_text())
    level = levels[false_alarms]["tuning_level"]["level"]
    if level is None:
        raise ValueError(f"{run_dir} has no alert level that keeps false alarms low")
    model = experiment.build_model(
        recipe["arch"],
        pretrained=False,
        anchor_sizes=experiment.ANCHORS.get(recipe["arch"], ()),
        score_floor=recipe["score_floor"],
        top_k=recipe["top_k"],
    )
    weights = run_dir / experiment.WEIGHTS_FILENAME
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    model.rpn._post_nms_top_n["testing"] = CANDIDATES
    if recipe["arch"] == "fasterrcnn_dinov2_small":
        # Same features, less work. Training needs the slower one to be repeatable.
        model.backbone.vit.set_attn_implementation("sdpa")
    return model, config, float(level)


def pictures(clip: Path, scratch: Path) -> Iterator[tuple[str, float, Path]]:
    """Each picture's name, its time in seconds and its file, in order.

    A video's pictures are written to `scratch` one at a time: ten minutes of 4K would
    not fit on a laptop's disk. The caller removes each one when it is done with it."""
    if clip.is_dir():
        found = [p for p in clip.iterdir() if p.suffix.lower() in SUFFIXES]
        found.sort(key=lambda p: ([int(n) for n in re.findall(r"\d+", p.stem)], p.name))
        for number, path in enumerate(found):
            yield path.name, number / PICTURES_PER_SECOND, path.resolve()
        return
    with av.open(str(clip)) as video:
        first = due = None
        for number, frame in enumerate(video.decode(video=0)):
            if frame.time is None:
                continue
            if first is None or due is None:
                first = due = frame.time  # some cameras do not start at 0
            if frame.time + 1e-6 < due:
                continue
            due += 1 / PICTURES_PER_SECOND
            if due <= frame.time:  # after a gap in the recording
                due = frame.time + 1 / PICTURES_PER_SECOND
            image = frame.to_image()
            if frame.rotation:  # a camera held sideways
                image = image.rotate(frame.rotation, expand=True)
            path = (scratch / f"{number}.png").resolve()
            image.save(path, compress_level=1)
            yield f"frame {number}", frame.time - first, path


def mark_clip(
    clip: Path,
    run_dir: Path,
    out: Path,
    *,
    false_alarms: str = "1.0",
    device: str = "cpu",
) -> dict[str, Any]:
    """Write the marked clip to `out` (.mp4) and every mark to a .csv beside it."""
    if out.exists() and clip.exists() and out.samefile(clip):
        raise ValueError("the marked clip would replace the original")
    model, config, level = load_run(run_dir, false_alarms)
    recipe = experiment.BaselineRecipe(**config["recipe"])
    spec = experiment.tile_spec(config["camera"], recipe)
    assert spec is not None
    out.parent.mkdir(parents=True, exist_ok=True)
    started, count, marks, marked = time.monotonic(), 0, 0, 0
    with tempfile.TemporaryDirectory() as folder:
        scratch = Path(folder)
        found = pictures(clip, scratch)
        following = next(found, None)
        if following is None:
            raise ValueError(f"no pictures in {clip}")
        with (
            av.open(str(out), "w") as video,
            out.with_suffix(".csv").open("w", newline="") as table,
        ):
            rows = csv.writer(table)
            rows.writerow(
                ["picture", "seconds", "left", "top", "right", "bottom", "score"]
            )
            stream = video.add_stream("libx264", rate=int(PICTURES_PER_SECOND))
            stream.codec_context.time_base = Fraction(1, 1000)
            size = None
            while following is not None:
                name, seconds, path = following
                with Image.open(path) as image:
                    record = {"image": str(path), "size": list(image.size)}
                (prediction,) = experiment.iter_predictions(
                    model,
                    experiment.TiledFrames([record], Path("/"), spec),
                    torch.device(device),
                    frame_top_k=recipe.frame_cap,
                )
                boxes = np.asarray(prediction.boxes)
                scores = np.asarray(prediction.scores)
                boxes, scores = boxes[scores >= level], scores[scores >= level]
                for box, score in zip(boxes, scores, strict=True):
                    place = [f"{v:.1f}" for v in box]
                    rows.writerow([name, f"{seconds:.2f}", *place, f"{score:.4f}"])
                count, marks = count + 1, marks + len(boxes)
                marked += bool(len(boxes))
                picture = draw(path, boxes)
                if path.parent == scratch.resolve():
                    path.unlink()
                if size is None:
                    size = picture.size
                    stream.codec_context.width, stream.codec_context.height = size
                    stream.codec_context.pix_fmt = "yuv420p"
                elif picture.size != size:  # a folder with pictures of two shapes
                    picture = ImageOps.pad(picture, size)
                shown = av.VideoFrame.from_image(picture)
                shown.pts, shown.time_base = round(seconds * 1000), Fraction(1, 1000)
                video.mux(stream.encode(shown))
                following = next(found, None)
            video.mux(stream.encode())
    return {
        "marked_clip": str(out),
        "pictures": count,
        "pictures_with_marks": marked,
        "marks": marks,
        "alert_level": level,
        "seconds_per_picture": round((time.monotonic() - started) / count, 2),
    }


def draw(path: Path, boxes: np.ndarray) -> Image.Image:
    """The picture with a box around each mark, at most `MAX_WIDTH` wide."""
    with Image.open(path) as source:
        image = source.convert("RGB")
    scale = min(1.0, MAX_WIDTH / image.width)
    # The video format needs an even width and height.
    size = (int(image.width * scale) // 2 * 2, int(image.height * scale) // 2 * 2)
    share = np.array([size[0] / image.width, size[1] / image.height] * 2)
    image = image.resize(size)
    pen = ImageDraw.Draw(image)
    width = max(2, size[0] // 640)
    for left, top, right, bottom in boxes * share:
        gap = 2 * width  # the box stands clear of the person
        pen.rectangle(
            (left - gap, top - gap, right + gap, bottom + gap),
            outline=MARK,
            width=width,
        )
    return image
