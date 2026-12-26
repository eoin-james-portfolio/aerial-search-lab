"""Mark the people in a drone clip: a clip goes in, the marked clip comes out (#441).

The clip is a video file or a folder of pictures. A video is read at the rate the
model learned from, `PICTURES_PER_SECOND`, and the marked clip plays at that rate.
Marks below the alert level, which was fixed on the run's tuning pictures, are not shown.
"""

from __future__ import annotations

import csv
import json
import re
import tempfile
import time
from collections.abc import Iterator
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
from PIL import Image, ImageDraw

from finetuned_detector import experiment

SUFFIXES = {".jpg", ".jpeg", ".png"}
MARK = (255, 60, 40)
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
    return model, config, float(level)


def pictures(clip: Path, scratch: Path) -> list[Path]:
    """The clip's pictures in order; a video's are written to `scratch` first."""
    if clip.is_dir():
        found = [p for p in clip.iterdir() if p.suffix.lower() in SUFFIXES]
        found.sort(key=lambda p: [int(n) for n in re.findall(r"\d+", p.stem)])
    else:
        found = list(_video_pictures(clip, scratch))
    if not found:
        raise ValueError(f"no pictures in {clip}")
    return found


def _video_pictures(clip: Path, scratch: Path) -> Iterator[Path]:
    with av.open(str(clip)) as video:
        due = 0.0
        for frame in video.decode(video=0):
            if frame.time is None or frame.time + 1e-6 < due:
                continue
            due += 1 / PICTURES_PER_SECOND
            path = scratch / f"{frame.time:010.2f}.png".replace(".", "_", 1)
            frame.to_image().save(path, compress_level=1)
            yield path


def mark_clip(
    clip: Path,
    run_dir: Path,
    out: Path,
    *,
    false_alarms: str = "1.0",
    device: str = "cpu",
    workers: int = 0,
) -> dict[str, Any]:
    """Write the marked clip to `out` (.mp4) and every mark to a .csv beside it."""
    model, config, level = load_run(run_dir, false_alarms)
    recipe = experiment.BaselineRecipe(**config["recipe"])
    spec = experiment.tile_spec(config["camera"], recipe)
    assert spec is not None
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as scratch:
        paths = [p.resolve() for p in pictures(clip, Path(scratch))]
        records = []
        for path in paths:
            with Image.open(path) as image:
                records.append({"image": str(path), "size": list(image.size)})
        frames = experiment.TiledFrames(records, Path("/"), spec)
        started, marks, marked = time.monotonic(), 0, 0
        with (
            av.open(str(out), "w") as video,
            out.with_suffix(".csv").open("w", newline="") as table,
        ):
            rows = csv.writer(table)
            rows.writerow(
                ["picture", "seconds", "left", "top", "right", "bottom", "score"]
            )
            stream = None
            found = experiment.iter_predictions(
                model,
                frames,
                torch.device(device),
                workers=workers,
                frame_top_k=recipe.frame_cap,
            )
            for number, (path, prediction) in enumerate(zip(paths, found, strict=True)):
                boxes = np.asarray(prediction.boxes)
                scores = np.asarray(prediction.scores)
                boxes, scores = boxes[scores >= level], scores[scores >= level]
                for box, score in zip(boxes, scores, strict=True):
                    rows.writerow(
                        [path.name, f"{number / PICTURES_PER_SECOND:.1f}"]
                        + [f"{v:.0f}" for v in box]
                        + [f"{score:.3f}"]
                    )
                marks, marked = marks + len(boxes), marked + bool(len(boxes))
                picture = draw(path, boxes)
                if stream is None:
                    stream = video.add_stream("libx264", rate=int(PICTURES_PER_SECOND))
                    stream.cctx.width, stream.cctx.height = picture.size
                    stream.cctx.pix_fmt = "yuv420p"
                elif picture.size != (stream.cctx.width, stream.cctx.height):
                    picture = picture.resize((stream.cctx.width, stream.cctx.height))
                video.mux(stream.encode(av.VideoFrame.from_image(picture)))
            assert stream is not None
            video.mux(stream.encode())
        seconds = time.monotonic() - started
    return {
        "marked_clip": str(out),
        "pictures": len(paths),
        "pictures_with_marks": marked,
        "marks": marks,
        "alert_level": level,
        "seconds_per_picture": round(seconds / len(paths), 2),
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
