"""One job for every WiSARD place, and the list of every clip (#440).

A place is one filming location on every day it was filmed. It is a check-up
place, hidden until the end, or free for learning without labels. `clips.tsv`,
beside this file, lists every image directory with its place, camera, flight,
job and counts. It is made from the pinned checksum list, which holds every
file name and size, so it can be rebuilt and checked without the footage.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import astuple, dataclass, fields
from pathlib import Path

from aerial_search.data.checksums import Entry
from aerial_search.data.folds import site_day
from aerial_search.data.wisard import (
    _IMAGE_SUFFIXES,
    _extract_frame_index,
)

CHECK_UP = "check-up"
HIDDEN = "hidden"
LEARNING = "unlabelled learning"
# The table under Route in initiatives/few-labels/initiative.md.
PLACE_JOBS = {
    "MtErie": CHECK_UP,
    "Carnation": CHECK_UP,
    "FHL": CHECK_UP,
    "Baker": CHECK_UP,
    "Karen": HIDDEN,
    "Airfield": HIDDEN,
    "Everson": HIDDEN,
    "Mission": HIDDEN,
    "SkookumCreek": LEARNING,
    "Bellingham": LEARNING,
    "SuddenValley": LEARNING,
    "Hannegan": LEARNING,
}
CHECK_UP_PLACES = tuple(p for p, job in PLACE_JOBS.items() if job == CHECK_UP)

# Directories that hold one recording cut into files: each starts, by the time
# in its file names, when the one before it ends, and its first picture matches
# the last picture before it. Two of them are the same flight, not two flights.
# 210327_Airfield_FLIR_IR_8 is a second copy of part of IR_6, labelled apart.
CONTINUOUS = (
    ("200910_Carnation_FLIR_IR_1", "200910_Carnation_FLIR_IR_2"),
    tuple(f"200910_Carnation_FLIR_IR_{n}" for n in (3, 4, 5, 6, 7)),
    tuple(f"200929_Karen_FLIR_IR_{n}" for n in (2, 3, 4, 5)),
    tuple(f"210327_Airfield_FLIR_IR_{n}" for n in (3, 4, 5)),
    tuple(f"210327_Airfield_FLIR_IR_{n}" for n in (6, 7, 1, 8)),
    ("210327_Airfield_FLIR_VIS_1", "210327_Airfield_FLIR_VIS_2"),
    ("210327_Airfield_FLIR_VIS_3", "210327_Airfield_FLIR_VIS_4"),
)
_FLIGHTS = {clip: parts[0] for parts in CONTINUOUS for clip in parts}

# Directories where labelling stops while people stay in view, with the first
# frame from which an empty label file means "not labelled", not "nobody there".
# Found by eye in the label check of milestone 1; the first is also the folds'
# override (#53).
LABELS_STOP = {
    "210924_FHL_Enterprise_IR_0404": 216,
    "210924_FHL_Enterprise_VIS_0407": 869,
    "220109_Baker_Enterprise_IR_1": 2051,
    "220109_Baker_Enterprise_IR_2": 0,
}

CLIPS_FILE = Path(__file__).resolve().parent / "clips.tsv"


@dataclass(frozen=True)
class Picture:
    """One image of the pinned list. `label` is its label file's SHA-256."""

    image: str
    frame: int
    label: str | None
    boxed: bool

    @property
    def clip(self) -> str:
        return self.image.split("/", 1)[0]

    @property
    def usable(self) -> bool:
        """Whether the picture has a label that can be trusted."""
        return self.label is not None and (
            self.boxed or empty_is_trusted(self.clip, self.frame)
        )


@dataclass(frozen=True)
class Clip:
    """One image directory. `labelled` counts label files, empty ones included;
    `with_people` those that hold a box; `usable` those that are trusted."""

    clip: str
    place: str
    camera: str
    flight: str
    job: str
    pictures: int
    labelled: int
    with_people: int
    usable: int


def empty_is_trusted(clip: str, frame: int) -> bool:
    """Whether an empty label file of this picture means that nobody is there."""
    return clip not in LABELS_STOP or frame < LABELS_STOP[clip]


def place_of(name: str) -> str:
    """The place in a WiSARD directory name or image path, whatever the date."""
    return site_day(name).split("_", 1)[1]


def camera_of(name: str) -> str:
    """The camera, rgb or thermal, from the VIS or IR in a directory name."""
    parts = set(name.split("/", 1)[0].split("_"))
    if ("VIS" in parts) == ("IR" in parts):
        raise ValueError(f"No single camera in the name {name!r}")
    return "rgb" if "VIS" in parts else "thermal"


def pictures_by_clip(entries: Iterable[Entry]) -> dict[str, list[Picture]]:
    """Every image of the pinned list by directory, in frame order."""
    files = {e.path: e for e in entries}
    clips: dict[str, list[Picture]] = {}
    for path in files:
        name = Path(path)
        if name.suffix.lower() not in _IMAGE_SUFFIXES:
            continue
        label = files.get(str(name.with_suffix(".txt")))
        picture = Picture(
            path,
            _extract_frame_index(name),
            label.sha256 if label else None,
            bool(label and label.size),
        )
        clips.setdefault(picture.clip, []).append(picture)
    for pictures in clips.values():
        pictures.sort(key=lambda p: p.frame)
    return dict(sorted(clips.items()))


def clip_table(pictures: Mapping[str, Sequence[Picture]]) -> list[Clip]:
    """The rows of clips.tsv. A place without a job raises KeyError."""
    return [
        Clip(
            name,
            place_of(name),
            camera_of(name),
            _FLIGHTS.get(name, name),
            PLACE_JOBS[place_of(name)],
            len(found),
            sum(p.label is not None for p in found),
            sum(p.boxed for p in found),
            sum(p.usable for p in found),
        )
        for name, found in pictures.items()
    ]


def clips_text(clips: Iterable[Clip]) -> str:
    """The text of clips.tsv."""
    rows = [[f.name for f in fields(Clip)], *(astuple(c) for c in clips)]
    return "".join("\t".join(map(str, row)) + "\n" for row in rows)


def read_clips(path: Path = CLIPS_FILE) -> dict[str, Clip]:
    """The committed list of clips, by directory name."""
    rows = [line.split("\t") for line in path.read_text().splitlines()[1:]]
    return {r[0]: Clip(r[0], r[1], r[2], r[3], r[4], *map(int, r[5:])) for r in rows}
