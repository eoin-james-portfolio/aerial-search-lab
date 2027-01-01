"""Draw the doc's pictures from real WiSARD frames, their boxes and the tool's marks.

    uv run python initiatives/few-labels/make_pictures.py

Writes to img/ beside this file, which git ignores until publishing is approved.
The frames are fixed below, picked for clarity. In `draw` green boxes are the dataset's
own labels and red marks a thing that is not a person.

`tool_output` shows the tool's own marks, read from outputs/marked/ (made by
`aerial-search mark`, see docs/knowledge/recipes.md) and compared with the labels as in
scoring: green for a mark on a person, red for a wrong mark, dashed red for a missed person.
"""

import csv
from collections import defaultdict
from pathlib import Path

import av
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
RAW = HERE.parents[1] / "data/raw/wisard-full"
GREEN, RED = (40, 200, 100), (235, 50, 35)
CARNATION = "210529_Carnation_Enterprise_VIS_0025/210529_Carnation_Enterprise_VIS_0025"
SKOOKUM = "200426_SkookumCreek_Mavic_Mini_VIS_0008"
EVERSON = "200528_Everson_Mavic_Mini_VIS_0031"
CLIPS = HERE.parents[1] / "shared/aerial_search/src/aerial_search/data/clips.tsv"
BAKER_HEAT = "220109_Baker_Enterprise_IR_1/DJI_0583 (1-10-2022 2-51-48 PM).mp4"
STUMP = "220109_Baker_Enterprise_VIS_1/DJI_0582 (1-10-2022 2-51-42 PM).mp4_00190.jpg"
MARKED = "210417_MtErie_Enterprise_VIS_0007"
WINDOW = (470, 1000, 1910, 1810)  # The part of the 4K picture that the clip shows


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


def overlap(a, b) -> float:
    wide = min(a[2], b[2]) - max(a[0], b[0])
    tall = min(a[3], b[3]) - max(a[1], b[1])
    if wide <= 0 or tall <= 0:
        return 0.0
    areas = sum((x[2] - x[0]) * (x[3] - x[1]) for x in (a, b))
    return wide * tall / (areas - wide * tall)


def compare(people: list, marks: list) -> tuple[list, list, list]:
    """Pair marks with people, surest mark first, at an overlap of 0.25."""
    right, wrong, missed = [], [], list(people)
    for mark in marks:
        best = max(missed, key=lambda person: overlap(mark, person), default=None)
        if best and overlap(mark, best) >= 0.25:
            missed.remove(best)
            right.append(mark)
        else:
            wrong.append(mark)
    return right, wrong, missed


def dashed(pen, box, step=14) -> None:
    x0, y0, x1, y1 = box
    for x in range(int(x0), int(x1), step * 2):
        for y in (y0, y1):
            pen.line((x, y, min(x + step, x1), y), fill=RED, width=5)
    for y in range(int(y0), int(y1), step * 2):
        for x in (x0, x1):
            pen.line((x, y, x, min(y + step, y1)), fill=RED, width=5)


def tool_output() -> None:
    """Save the tool's marks on one clip: a film, three close-ups and a before and after."""
    marks = defaultdict(list)
    with (HERE.parents[1] / f"outputs/marked/{MARKED}.csv").open() as file:
        for row in csv.DictReader(file):
            box = [float(row[k]) for k in ("left", "top", "right", "bottom")]
            marks[row["picture"]].append((float(row["score"]), box))
    frames = sorted(p for p in (RAW / MARKED).iterdir() if p.suffix != ".txt")
    width, height = Image.open(frames[0]).size
    results = []
    for path in frames:
        people = []
        for line in path.with_suffix(".txt").read_text().splitlines():
            x, y, w, h = (float(v) for v in line.split()[1:5])
            left, top = (x - w / 2) * width, (y - h / 2) * height
            people.append([left, top, left + w * width, top + h * height])
        results.append(
            compare(people, [b for _, b in sorted(marks[path.name], reverse=True)])
        )

    def picture(number: int, window, size, boxes=True) -> Image.Image:
        image = Image.open(frames[number]).convert("RGB").crop(window)
        image = image.resize(size, Image.Resampling.LANCZOS)
        pen = ImageDraw.Draw(image)
        scale = size[0] / (window[2] - window[0])
        for kind, group in enumerate(results[number] if boxes else ()):
            for x0, y0, x1, y1 in group:
                box = [
                    (v - window[i % 2]) * scale for i, v in enumerate((x0, y0, x1, y1))
                ]
                if kind == 2:
                    dashed(pen, box)
                else:
                    pen.rectangle(box, outline=(GREEN, RED)[kind], width=5)
        return image

    def close(name: str, number: int, x: int, y: int, wide=420, boxes=True) -> None:
        window = (x - wide // 2, y - wide // 3, x + wide // 2, y + wide // 3)
        picture(number, window, (720, 480), boxes).save(HERE / "img" / name, quality=86)

    close("tool-right.jpg", 130, 1700, 1480)
    close("tool-wrong.jpg", 150, 2320, 544)
    close("tool-missed.jpg", 168, 860, 1560)
    close("tool-in.jpg", 149, 1700, 1440, 840, boxes=False)
    close("tool-out.jpg", 149, 1700, 1440, 840)
    shown = range(120, len(frames))
    with av.open(
        str(HERE / "img" / "tool.mp4"), "w", options={"movflags": "faststart"}
    ) as film:
        stream = film.add_stream(
            "libx264", rate=5, options={"crf": "31", "preset": "slow"}
        )
        size = stream.codec_context
        size.width, size.height, size.pix_fmt = 960, 540, "yuv420p"
        for number in shown:
            image = picture(number, WINDOW, (960, 540))
            film.mux(stream.encode(av.VideoFrame.from_image(image)))
        film.mux(stream.encode())
    picture(130, WINDOW, (960, 540)).save(HERE / "img" / "tool.jpg", quality=84)
    for title, part in (
        ("whole clip", results),
        ("part shown", results[shown.start :]),
    ):
        right, wrong, missed = (sum(len(r[i]) for r in part) for i in range(3))
        print(
            f"{title}: {right} of {right + missed} found, {wrong / len(part):.2f} wrong a picture"
        )


def main() -> None:
    (HERE / "img").mkdir(exist_ok=True)
    draw("tiny", RAW / f"{CARNATION}_00000208.jpg", (0.616, 0.511), 0.1)
    draw("learn", middle(SKOOKUM), share=1.0, boxes=False)
    draw("check", RAW / f"{CARNATION}_00001309.jpg", (0.52, 0.45), 0.4)
    draw("hidden", middle(EVERSON), (0.5, 0.35), 0.6, boxes=False)
    draw("labelled", RAW / f"{BAKER_HEAT}_02030.jpg", share=1.0)
    draw("unlabelled", RAW / f"{BAKER_HEAT}_02060.jpg", share=1.0)
    place_map()
    tool_output()
    draw("stump", RAW / STUMP, (0.126, 0.449), 0.2, False, (222, 450, 261, 519))


if __name__ == "__main__":
    main()
