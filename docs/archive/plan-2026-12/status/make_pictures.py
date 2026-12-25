"""Draw the project page's pictures from real frames and saved predictions.

    uv run python docs/archive/plan-2026-12/status/make_pictures.py [--root <checkout with data/ and outputs/>]

Writes to img/ beside this file, which git ignores until publishing is approved. Boxes are
drawn at the score cutoff of the number shown beside them: one false alarm per
picture, or the cutoff milestone 05 chose for self-made labels. Green is a person
found; red is a person missed, or a wrong box. The frames are fixed below.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

OUT = Path(__file__).resolve().parents[1] / "status" / "img"
GREEN, RED = (40, 200, 100), (235, 50, 35)
CARNATION = "210529_Carnation_Enterprise"
FHL = "210924_FHL_Enterprise"
MTERIE = "210417_MtErie_Enterprise"
BAKER = "220109_Baker_Enterprise_VIS_1/DJI_0582 (1-10-2022 2-51-42 PM).mp4"
VIS, IR = f"{CARNATION}_VIS_0025", f"{CARNATION}_IR_0024"

# Name, frame, box, colour, side of the crop in source pixels.
CROPS = [
    ("person-large", f"{VIS}/{VIS}_00001309.jpg", (1010, 411, 1055, 496), GREEN, 160),
    ("person-small", f"{VIS}/{VIS}_00000643.jpg", (795, 502, 815, 524), RED, 160),
    ("person-tiny", f"{VIS}/{VIS}_00000208.jpg", (1178, 545, 1188, 560), RED, 160),
    ("carnation-heat", f"{IR}/{IR}_00000857.jpg", (294, 217, 304, 229), RED, 96),
    (
        "fhl-heat",
        f"{FHL}_IR_0402/DJI_0402.mp4_00178.jpg",
        (230, 393, 248, 420),
        GREEN,
        96,
    ),
    (
        "self-right",
        f"{FHL}_VIS_0407/DJI_0407.mp4_00219.jpg",
        (1246, 793, 1284, 853),
        GREEN,
        144,
    ),
    (
        "self-missed",
        f"{FHL}_VIS_0401/{FHL}_VIS_0401.mp4_00732.jpg",
        (833, 477, 849, 508),
        RED,
        144,
    ),
    ("self-wrong", f"{BAKER}_00190.jpg", (222, 450, 261, 519), RED, 144),
]


def read_test(root: Path, fold: str) -> dict[str, np.ndarray]:
    """The labelled boxes of each colour test frame, in source pixels."""
    path = root / "data/manifests/wisard-full/folds" / fold / "rgb/test.jsonl"
    frames = {}
    for line in path.read_text().splitlines():
        record = json.loads(line)
        width, height = record["size"]
        boxes = [
            (
                (b["x_center"] - b["width"] / 2) * width,
                (b["y_center"] - b["height"] / 2) * height,
                (b["x_center"] + b["width"] / 2) * width,
                (b["y_center"] + b["height"] / 2) * height,
            )
            for b in record["boxes"]
        ]
        frames[record["image"]] = np.array(boxes).reshape(-1, 4)
    return frames


def match(boxes: np.ndarray, scores: np.ndarray, truth: np.ndarray) -> list[int]:
    """The person each box finds at an overlap of 0.25, or -1; best score first."""
    found = [-1] * len(boxes)
    if not len(truth) or not len(boxes):
        return found
    low = np.maximum(boxes[:, None, :2], truth[None, :, :2])
    high = np.minimum(boxes[:, None, 2:], truth[None, :, 2:])
    shared = np.prod(np.clip(high - low, 0, None), axis=2)
    areas = [np.prod(b[:, 2:] - b[:, :2], axis=1) for b in (boxes, truth)]
    overlap = shared / (areas[0][:, None] + areas[1][None] - shared)
    for i in np.argsort(-scores, kind="stable"):
        free = [j for j in range(len(truth)) if j not in found]
        best = max(free, key=lambda j: overlap[i, j], default=-1)
        if best >= 0 and overlap[i, best] >= 0.25:
            found[i] = best
    return found


def people_found(root: Path, run: str, truth: dict, image: str) -> set[int]:
    """Who the run finds in `image` at one false alarm per picture."""
    scores, right, wanted = [], [], ([], [])
    for line in (root / run / "test_predictions.jsonl").read_text().splitlines():
        row = json.loads(line)
        if row.get("image") not in truth:
            continue
        score = np.array(row["scores"])
        found = match(np.array(row["boxes"]).reshape(-1, 4), score, truth[row["image"]])
        scores.extend(score)
        right.extend(j >= 0 for j in found)
        if row["image"] == image:
            wanted = (score, found)
    order = np.argsort(-np.array(scores), kind="stable")
    alarms = np.cumsum(~np.array(right)[order])
    kept = np.searchsorted(alarms, len(truth), side="right")
    cutoff = np.array(scores)[order][kept - 1]
    return {j for s, j in zip(*wanted, strict=True) if s >= cutoff and j >= 0}


def draw(image: Image.Image, boxes: list, crop: tuple, width: int) -> Image.Image:
    """`crop` of `image`, `width` pixels wide, with (box, colour) pairs drawn."""
    left, top, right, bottom = crop
    scale = width / (right - left)
    size = (width, round((bottom - top) * scale))
    out = image.crop(crop).resize(size, Image.Resampling.LANCZOS)
    pen = ImageDraw.Draw(out)
    for (x1, y1, x2, y2), colour in boxes:
        ring = ((x1 - left) * scale - 6, (y1 - top) * scale - 6)
        ring += ((x2 - left) * scale + 6, (y2 - top) * scale + 6)
        pen.rectangle(ring, outline=colour, width=4)
    return out


def save(image: Image.Image, name: str) -> None:
    image.save(OUT / f"{name}.jpg", quality=84)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", type=Path, default=Path(__file__).resolve().parents[4]
    )
    root = parser.parse_args().root
    raw = root / "data/raw/wisard-full"
    OUT.mkdir(parents=True, exist_ok=True)

    def load(name: str) -> Image.Image:
        return Image.open(raw / name).convert("RGB")

    for name, frame, box, colour, side in CROPS:
        image = load(frame)
        left = min(max(0, (box[0] + box[2] - side) // 2), image.width - side)
        top = min(max(0, (box[1] + box[3] - side) // 2), image.height - side)
        crop = (left, top, left + side, top + side)
        save(draw(image, [(box, colour)], crop, 480), name)

    fold, frame = "220109_Baker", f"{BAKER}_01117.jpg"
    truth = read_test(root, fold)
    for name, arm in (("baker-before", "cache"), ("baker-after", "tiled")):
        run = f"outputs/milestone-04/rgb-{fold}-10pct-{arm}-seed7"
        found = people_found(root, run, truth, frame)
        print(name, len(found), "of", len(truth[frame]))
        boxes = [(b, GREEN if i in found else RED) for i, b in enumerate(truth[frame])]
        save(draw(load(frame), boxes, (430, 100, 1710, 940), 1000), name)

    fold = "210417_MtErie"
    frame = f"{MTERIE}_VIS_0003/{MTERIE}_VIS_0003_00000000.jpeg"
    crop = (570, 0, 3270, 2160)
    plain = draw(load(frame), [], crop, 800)
    for name in ("how-1", "pair-colour"):
        save(plain, name)
    heat = load(f"{MTERIE}_IR_0004/{MTERIE}_IR_0004_00000001.jpeg")
    save(heat.resize((800, 640), Image.Resampling.LANCZOS), "pair-heat")
    grid, scale = plain.copy(), 800 / (crop[2] - crop[0])
    pen = ImageDraw.Draw(grid)
    for x in range(1024, crop[2], 512):  # tiles start every 512 by 224 pixels
        pen.line([((x - crop[0]) * scale, 0), ((x - crop[0]) * scale, 640)], width=2)
    for y in range(224, crop[3], 224):
        pen.line([(0, y * scale), (800, y * scale)], width=2)
    save(grid, "how-2")
    truth = read_test(root, fold)
    run = f"outputs/milestone-04/rgb-{fold}-10pct-tiled-seed7"
    found = people_found(root, run, truth, frame)
    print("how-3", len(found), "of", len(truth[frame]))
    boxes = [(b, GREEN if i in found else RED) for i, b in enumerate(truth[frame])]
    save(draw(load(frame), boxes, crop, 800), "how-3")


if __name__ == "__main__":
    main()
