"""Draw the doc's pictures from real WiSARD frames and their hand-drawn boxes.

    uv run python initiatives/few-labels/make_pictures.py

Writes to img/ beside this file, which git ignores until publishing is approved.
The frames are fixed below, picked for clarity. Green boxes are the dataset's own
labels; red marks a thing that is not a person.
"""

import csv
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
RAW = HERE.parents[1] / "data/raw/wisard-full"
GREEN, RED = (40, 200, 100), (235, 50, 35)
CARNATION = "210529_Carnation_Enterprise_VIS_0025/210529_Carnation_Enterprise_VIS_0025"
SKOOKUM = "200426_SkookumCreek_Mavic_Mini_VIS_0008"
EVERSON = "200528_Everson_Mavic_Mini_VIS_0031"
CLIPS = HERE.parents[1] / "shared/aerial_search/src/aerial_search/data/clips.tsv"
BAKER_HEAT = "220109_Baker_Enterprise_IR_1/DJI_0583 (1-10-2022 2-51-48 PM).mp4"
    "210417_MtErie_Enterprise_IR_0008/210417_MtErie_Enterprise_IR_0008_out_frame"
)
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


def place_map() -> None:
    """Every place under its job, with one frame and its picture counts."""
    jobs = {
        "unlabelled learning": ("Study, without labels", (120, 120, 130)),
        "check-up": ("Check-up", (45, 110, 220)),
        "hidden": ("Hidden until the end", (120, 70, 170)),
    }
    names = {"FHL": "Friday Harbor", "MtErie": "Mt Erie"}
    names |= {"SkookumCreek": "Skookum Creek", "SuddenValley": "Sudden Valley"}
    rows = list(csv.DictReader(CLIPS.open(), delimiter="\t"))
    sheet = Image.new("RGB", (1600, 1130), "white")
    pen = ImageDraw.Draw(sheet)
    big, small = (ImageFont.load_default(size) for size in (32, 24))
    for row, (job, (title, colour)) in enumerate(jobs.items()):
        top = 10 + row * 375
        pen.rectangle((10, top, 1590, top + 46), fill=colour)
        pen.text((24, top + 5), title, fill="white", font=big)
        places = sorted({r["place"] for r in rows if r["job"] == job})
        for column, place in enumerate(places):
            mine = [r for r in rows if r["place"] == place]
            count = {
                camera: sum(int(r["pictures"]) for r in mine if r["camera"] == camera)
                for camera in ("rgb", "thermal")
            }
            colour_clips = [r for r in mine if r["camera"] == "rgb"]
            clip = max(colour_clips, key=lambda r: int(r["pictures"]))["clip"]
            image = Image.open(middle(clip)).convert("RGB").resize((382, 215))
            left = 10 + column * 399
            sheet.paste(image, (left, top + 54))
            pen.text((left, top + 272), names.get(place, place), fill="black", font=big)
            text = f"{count['rgb']:,} colour, {count['thermal']:,} heat"
            pen.text((left, top + 312), text, fill=(80, 80, 80), font=small)
    sheet.save(HERE / "img" / "places.jpg", quality=86)


def main() -> None:
    (HERE / "img").mkdir(exist_ok=True)
    carnation = RAW / f"{CARNATION}_00000643.jpg"
    draw("clip", carnation, (0.45, 0.5), 0.72, boxes=False)
    draw("marked", carnation, (0.45, 0.5), 0.72)
    draw("tiny", RAW / f"{CARNATION}_00000208.jpg", (0.616, 0.511), 0.1)
    draw("learn", middle(SKOOKUM), share=1.0, boxes=False)
    draw("check", RAW / f"{CARNATION}_00001309.jpg", (0.52, 0.45), 0.4)
    draw("hidden", middle(EVERSON), (0.5, 0.35), 0.6, boxes=False)
    draw("labelled", RAW / f"{BAKER_HEAT}_02030.jpg", share=1.0)
    draw("unlabelled", RAW / f"{BAKER_HEAT}_02060.jpg", share=1.0)
    place_map()
    draw("stump", RAW / STUMP, (0.126, 0.449), 0.2, False, (222, 450, 261, 519))


if __name__ == "__main__":
    main()
