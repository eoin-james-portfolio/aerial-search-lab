"""Which unlabelled pictures DINOv2 studies, and how often each is drawn (milestone 4).

Counting every picture the same would let a few long clips and one city dataset decide
what the model learns: colour's 5,802 WiSARD pictures come from 12 clips. So each source
has a fixed share, split between its clips by the square root of their lengths: a long clip
counts for more than a short one, but not in proportion. Equal parts would show the 41
pictures of the shortest clip about 50 times each in 2,000 steps of 32. The shares were chosen by looking at samples, before any training.

WiSARD's pictures come from the pinned list of the four study places. A public source is
refused unless it holds exactly the pictures that were counted and looked at.
"""

import hashlib
import re
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from math import sqrt
from pathlib import Path

from aerial_search.data.few_labels import load_unlabelled


@dataclass(frozen=True)
class Source:
    share: float
    folders: tuple[str, ...]  # under the public pictures' root
    count: int
    names: str  # SHA-256 of the sorted paths, one a line
    clip: Callable[[str], str]


def one_clip(name: str) -> str:
    return ""


def own_clip(name: str) -> str:
    return name


def pop_clip(name: str) -> str:
    """F16_0482_30.325.JPG is of flight F16."""
    found = re.match(r"([A-Z]\d+)_", name)
    if not found:
        raise ValueError(f"{name} names no flight")
    return found[1]


WISARD = {"rgb": 0.40, "thermal": 0.25}
PUBLIC = {
    "rgb": {
        # One picture from each of 500 clips: woods, fields, snow, beach.
        "nomad": Source(
            0.25,
            ("nomad/files",),
            500,
            "049062dcde15688ad57976e0e4e7e83e089b1ac60ca46b28b9df928fde4d9dd7",
            own_clip,
        ),
        "sard": Source(
            0.25,
            ("sard/files/SARD",),  # not Corr: copies with added fog, frost or blur
            1983,
            "619543400c9244de3d01f8a6e9f08639fc45e6e7da33dda059f06e9f3971a55a",
            one_clip,
        ),
        # City streets, many at night: few, for variety only.
        "rgbtdroneperson": Source(
            0.10,
            (
                "rgbtdroneperson/files/train/visible",
                "rgbtdroneperson/files/val/visible",
            ),
            6125,
            "ec28fc05263aae572380bbe41e1964f3154e4c8d2afc0770aed216021ba64c2d",
            one_clip,
        ),
    },
    "thermal": {
        "pop": Source(
            0.45,
            tuple(
                f"pop/files/POP/{part}/JPEGImages" for part in ("train", "val", "test")
            ),
            8768,
            "06d171e1b0f67cfcdbaa22728c1f16760ee4ff06109cca9267bc4c3c03c4d550",
            pop_clip,
        ),
        "rgbtdroneperson": Source(
            0.30,
            (
                "rgbtdroneperson/files/train/thermal",
                "rgbtdroneperson/files/val/thermal",
            ),
            6125,
            "f9bb7bd063b00258615d0ffedf0d5a1e37ce8ed0787569adfc0d23ab63d5aed1",
            one_clip,
        ),
    },
}


@dataclass(frozen=True)
class Picture:
    path: Path
    source: str
    clip: str
    chance: float  # of being the next picture drawn; all of them add up to 1


def shared_out(
    source: str, share: float, clips: list[tuple[Path, str]]
) -> list[Picture]:
    """The source's share, by the square root of each clip's length."""
    sizes = Counter(clip for _, clip in clips)
    whole = sum(sqrt(size) for size in sizes.values())
    return [
        Picture(path, source, clip, share / whole / sqrt(sizes[clip]))
        for path, clip in clips
    ]


def study_pictures(
    camera: str, *, lists: Path, wisard: Path, public: Path
) -> list[Picture]:
    """Every picture one camera's model may study, in a fixed order."""
    records = load_unlabelled(lists, camera)
    mine = [(wisard / r["image"], r["collection_id"]) for r in records]
    missing = [path for path, _ in mine if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} study pictures, such as {missing[0]}")
    pictures = shared_out("wisard", WISARD[camera], mine)
    for name, source in PUBLIC[camera].items():
        found = sorted(
            path.relative_to(public).as_posix()
            for folder in source.folders
            for path in (public / folder).glob("*")
            if path.suffix.lower() == ".jpg"
        )
        names = hashlib.sha256("\n".join(found).encode()).hexdigest()
        if (len(found), names) != (source.count, source.names):
            raise ValueError(
                f"{name}: {len(found)} pictures, not the {source.count} seen"
            )
        clips = [(public / path, source.clip(Path(path).name)) for path in found]
        pictures += shared_out(name, source.share, clips)
    return pictures
