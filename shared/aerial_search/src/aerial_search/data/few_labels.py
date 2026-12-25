"""The lists of the few-labels test: four rounds, final sets, learning pools (#440).

In a round one check-up place is the test, and the other three supply training
and tuning. The final sets draw on all four. Each camera is on its own. At each
place the flight with the fewest pictures is kept for tuning, in every draw;
training never uses it. A draw shares its pictures evenly over the flights and
takes them at even steps through each flight, so that neighbouring, nearly
equal pictures are not drawn together. The start is random, and the three draws
start a third of a step apart, so that they do not repeat each other's
pictures. Empty pictures are drawn as they come.

Layout under the destination, per camera::

    <camera>/unlabelled.jsonl
    <camera>/<place>/test.jsonl, train_all.jsonl
    <camera>/<place or "final">/train_draw<seed>.jsonl, validation_draw<seed>.jsonl

`few_labels.tsv`, beside this file, pins every list twice: by the pictures it
names, which a test draws again without the footage, and by the file's bytes.
"""

from __future__ import annotations

import hashlib
import random
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict
from pathlib import Path

from aerial_search.data.checksums import Entry, _sha256
from aerial_search.data.folds import ImageSize, Record, _jsonl, _read, site_day
from aerial_search.data.footage import (
    CHECK_UP_PLACES,
    FINAL,
    LEARNING,
    PLACE_JOBS,
    Picture,
    camera_of,
    check_lists,
    clip_table,
    pictures_by_clip,
    place_of,
)
from aerial_search.data.wisard import BoundingBox, load_boxes

CAMERAS = ("rgb", "thermal")
SEEDS = (7, 8, 9)  # one draw per repeat
TRAIN = 60
TUNING = 100
# Two boxes that overlap this much (IoU) are one person labelled twice. By eye,
# all 25 pairs from 0.80 to 0.85 were one person, and so were 20 of 23 from 0.75
# to 0.80, but one of those was a real group.
SAME_PERSON = 0.8
PINS_FILE = Path(__file__).resolve().parent / "few_labels.tsv"

Flights = dict[str, list[Picture]]
Lists = dict[str, list[Picture]]


def flights_of(
    pictures: Mapping[str, Sequence[Picture]], place: str, camera: str
) -> tuple[Flights, Flights]:
    """The usable pictures of a place's training flights and tuning flight."""
    usable: Flights = {}
    total: dict[str, int] = {}
    for clip in clip_table(pictures):
        if (clip.place, clip.camera) == (place, camera) and clip.usable:
            total[clip.flight] = total.get(clip.flight, 0) + clip.pictures
            usable.setdefault(clip.flight, []).extend(
                p for p in pictures[clip.clip] if p.usable
            )
    if len(usable) < 2:
        raise ValueError(f"{place} {camera}: training and tuning need two flights")
    held = min(total, key=lambda flight: (total[flight], flight))
    return usable, {held: usable.pop(held)}


def draw(flights: Flights, count: int, key: str, seed: int) -> list[Picture]:
    """`count` pictures, shared evenly over flights and spread through each.

    Only Random.random is used: its sequence for a seed is fixed across Python
    versions.
    """
    rng = random.Random(f"{seed}/{key}")
    drawn: list[Picture] = []
    names = sorted(sorted(flights), key=lambda _: rng.random())
    for name, share in zip(names, _shares(count, len(names)), strict=True):
        found = flights[name]
        if len(found) < share:
            raise ValueError(f"{name}: {share} pictures wanted, {len(found)} usable")
        shared = random.Random(f"{key}/{name}").random()  # the same in every draw
        start = (shared + seed / len(SEEDS)) % 1
        drawn += [found[int((i + start) * len(found) / share)] for i in range(share)]
    return drawn


def choose(pictures: Mapping[str, Sequence[Picture]]) -> dict[str, Lists]:
    """Every list as pictures, by set ("rgb/Baker", "rgb/final", "rgb") and file."""
    sets: dict[str, Lists] = {}
    for camera in CAMERAS:
        at = {place: flights_of(pictures, place, camera) for place in CHECK_UP_PLACES}
        sets[camera] = {
            "unlabelled": [
                p
                for clip in clip_table(pictures)
                if clip.job == LEARNING and clip.camera == camera
                for p in pictures[clip.clip]
            ]
        }
        for name in (*CHECK_UP_PLACES, FINAL):
            places = [p for p in CHECK_UP_PLACES if p != name]
            lists: Lists = {}
            if name != FINAL:
                lists["test"] = _all(at[name][0]) + _all(at[name][1])
                lists["train_all"] = [p for q in places for p in _all(at[q][0])]
            for seed in SEEDS:
                for part, (role, count) in enumerate(
                    (("train", TRAIN), ("validation", TUNING))
                ):
                    lists[f"{role}_draw{seed}"] = [
                        p
                        for place, share in zip(
                            places, _shares(count, len(places)), strict=True
                        )
                        for p in draw(
                            at[place][part], share, f"{camera}/{place}/{role}", seed
                        )
                    ]
            sets[f"{camera}/{name}"] = lists
    for lists in sets.values():
        for found in lists.values():
            found.sort(key=lambda p: (p.clip, p.frame))
    return sets


def picture_hash(pictures: Iterable[Picture]) -> str:
    """SHA-256 of the image paths of a list."""
    return hashlib.sha256(
        "".join(f"{p.image}\n" for p in pictures).encode()
    ).hexdigest()


def read_pins(path: Path = PINS_FILE) -> dict[str, tuple[int, str, str]]:
    """Pictures, picture hash and file hash of every list, by path."""
    rows = [line.split("\t") for line in path.read_text().splitlines()[1:]]
    return {name: (int(n), images, file) for name, n, images, file in rows}


def write_lists(
    source: Path,
    destination: Path,
    entries: Sequence[Entry],
    image_size: ImageSize,
    *,
    pins: Path = PINS_FILE,
    accept: bool = False,
) -> dict[str, tuple[int, str, str]]:
    """Build every list from the footage, check it, and write it.

    Nothing is written if a list mixes jobs, a label file differs from the
    pinned one, or a list differs from `pins`; `accept` replaces `pins`.
    """
    cache: dict[str, Record] = {}

    def record(picture: Picture) -> Record:
        if picture.image not in cache:
            cache[picture.image] = _record(source, picture, image_size)
        return cache[picture.image]

    texts: dict[str, str] = {}
    found: dict[str, tuple[int, str, str]] = {}
    for name, lists in choose(pictures_by_clip(entries)).items():
        built = {f: [record(p) for p in ps] for f, ps in lists.items()}
        _check_set(name, built)
        for file, records in built.items():
            path = f"{name}/{file}.jsonl"
            texts[path] = _jsonl(records)
            digest = hashlib.sha256(texts[path].encode()).hexdigest()
            found[path] = (len(records), picture_hash(lists[file]), digest)
    if accept:
        header = ("list", "pictures", "images_sha256", "file_sha256")
        rows = [header, *((path, *pin) for path, pin in found.items())]
        pins.write_text("".join("\t".join(map(str, row)) + "\n" for row in rows))
    elif found != read_pins(pins):
        raise ValueError(f"the lists differ from {pins.name}; nothing was written")
    for path, text in texts.items():
        (destination / path).parent.mkdir(parents=True, exist_ok=True)
        (destination / path).write_text(text)
    return found


def load_lists(
    root: Path, camera: str, test_place: str, seed: int, *, every_label: bool = False
) -> dict[str, list[dict]]:
    """Training, validation and test records of one round, or of "final".

    Refuses files that differ from the pinned ones, and lists that mix jobs.
    The final sets have no test here: the hidden places are not listed.
    """
    files = {
        "train": "train_all" if every_label else f"train_draw{seed}",
        "validation": f"validation_draw{seed}",
    }
    if test_place != FINAL:
        files["test"] = "test"
    lists = {r: _load(root, f"{camera}/{test_place}/{f}") for r, f in files.items()}
    check_lists(lists, camera=camera, test_place=test_place)
    return lists


def load_unlabelled(root: Path, camera: str) -> list[dict]:
    """The pictures one camera may learn from without labels."""
    records = _load(root, f"{camera}/unlabelled")
    check_lists({"unlabelled": records}, camera=camera, test_place=None)
    return records


def _load(root: Path, name: str) -> list[dict]:
    path = root / f"{name}.jsonl"
    if _sha256(path) != read_pins(PINS_FILE)[f"{name}.jsonl"][2]:
        raise ValueError(f"{path} differs from {PINS_FILE.name}; write the lists again")
    return _read(path)


def _check_set(name: str, lists: Mapping[str, list[Record]]) -> None:
    """Check every training list of a set against every tuning list it meets."""
    camera, _, place = name.partition("/")
    if not place:
        check_lists(lists, camera=camera, test_place=None)
        return
    if place != FINAL:
        check_lists({"test": lists["test"]}, camera=camera, test_place=place)
    for seed in SEEDS:
        for train in {f"train_draw{seed}", "train_all"} & lists.keys():
            pair = {
                "train": lists[train],
                "validation": lists[f"validation_draw{seed}"],
            }
            check_lists(pair, camera=camera, test_place=place)


def _record(source: Path, picture: Picture, image_size: ImageSize) -> Record:
    record: Record = {
        "site_day": site_day(picture.image),
        "collection_id": picture.clip,
        "frame": picture.frame,
        "camera": camera_of(picture.clip),
        "image": picture.image,
        "size": list(image_size(picture.image)),
    }
    if PLACE_JOBS[place_of(picture.image)] == LEARNING:
        return record  # its label, if it has one, is not read
    label = (source / picture.image).with_suffix(".txt")
    if _sha256(label) != picture.label:
        raise ValueError(f"{label} differs from the pinned list")
    boxes = [asdict(box) for box in one_box_each(load_boxes(label))]
    if bool(boxes) != picture.boxed:
        raise ValueError(f"{label}: no box is left, but the file is not empty")
    return record | {"boxes": boxes}


def one_box_each(boxes: Iterable[BoundingBox]) -> list[BoundingBox]:
    """The boxes without second copies: the first box of a person is kept."""
    kept: list[BoundingBox] = []
    for box in boxes:
        if all(_overlap(box, other) < SAME_PERSON for other in kept):
            kept.append(box)
    return kept


def _overlap(a: BoundingBox, b: BoundingBox) -> float:
    def shared(a_mid: float, a_size: float, b_mid: float, b_size: float) -> float:
        low = max(a_mid - a_size / 2, b_mid - b_size / 2)
        return max(0.0, min(a_mid + a_size / 2, b_mid + b_size / 2) - low)

    both = shared(a.x_center, a.width, b.x_center, b.width) * shared(
        a.y_center, a.height, b.y_center, b.height
    )
    return both / (a.width * a.height + b.width * b.height - both)


def _shares(count: int, parts: int) -> list[int]:
    return [count // parts + (i < count % parts) for i in range(parts)]


def _all(flights: Flights) -> list[Picture]:
    return [p for found in flights.values() for p in found]
