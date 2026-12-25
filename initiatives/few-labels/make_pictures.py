"""Draw the doc's pictures from real WiSARD frames and their hand-drawn boxes.

    uv run python initiatives/few-labels/make_pictures.py

Writes to img/ beside this file, which git ignores until publishing is approved.
The frames are fixed below, picked for clarity. Green boxes are the dataset's own
labels; red marks a thing that is not a person.
"""

from pathlib import Path

from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
RAW = HERE.parents[1] / "data/raw/wisard-full"
GREEN, RED = (40, 200, 100), (235, 50, 35)
CARNATION = "210529_Carnation_Enterprise_VIS_0025/210529_Carnation_Enterprise_VIS_0025"
SKOOKUM = "200426_SkookumCreek_Mavic_Mini_VIS_0008"
EVERSON = "200528_Everson_Mavic_Mini_VIS_0031"
STUMP = "220109_Baker_Enterprise_VIS_1/DJI_0582 (1-10-2022 2-51-42 PM).mp4_00190.jpg"


def middle(clip: str) -> Path:
    frames = sorted(p for p in (RAW / clip).iterdir() if p.suffix != ".txt")
    return frames[len(frames) // 2]


def draw(name: str, path: Path, centre=(0.5, 0.5), share=0.5, boxes=True, wrong=None):
    """Save a 3:2 crop covering `share` of the frame's width."""
    image = Image.open(path).convert("RGB")
    width, height = image.size
    wide = min(width * share, height * 1.5)
    tall = wide * 2 / 3
    left = min(max(centre[0] * width - wide / 2, 0), width - wide)
    top = min(max(centre[1] * height - tall / 2, 0), height - tall)
    scale = 720 / wide
    image = image.crop((int(left), int(top), int(left + wide), int(top + tall)))
    image = image.resize((720, 480), Image.Resampling.LANCZOS)
    pen = ImageDraw.Draw(image)
    marks = [(wrong, RED)] if wrong else []
    if boxes:
        for line in path.with_suffix(".txt").read_text().splitlines():
            x, y, w, h = (float(v) for v in line.split()[1:5])
            box = ((x - w / 2) * width, (y - h / 2) * height)
            marks.append(((*box, box[0] + w * width, box[1] + h * height), GREEN))
    for (x0, y0, x1, y1), colour in marks:
        a, b = ((x0 - left) * scale - 5, (y0 - top) * scale - 5)
        c, d = ((x1 - left) * scale + 5, (y1 - top) * scale + 5)
        pen.rectangle((a, b, c, d), outline=colour, width=4)
    image.save(HERE / "img" / f"{name}.jpg", quality=84)


def main() -> None:
    (HERE / "img").mkdir(exist_ok=True)
    carnation = RAW / f"{CARNATION}_00000643.jpg"
    draw("clip", carnation, (0.45, 0.5), 0.72, boxes=False)
    draw("marked", carnation, (0.45, 0.5), 0.72)
    draw("tiny", RAW / f"{CARNATION}_00000208.jpg", (0.616, 0.511), 0.1)
    draw("learn", middle(SKOOKUM), share=1.0, boxes=False)
    draw("check", RAW / f"{CARNATION}_00001309.jpg", (0.52, 0.45), 0.4)
    draw("hidden", middle(EVERSON), (0.5, 0.35), 0.6, boxes=False)
    draw("stump", RAW / STUMP, (0.126, 0.449), 0.2, False, (222, 450, 261, 519))


if __name__ == "__main__":
    main()
