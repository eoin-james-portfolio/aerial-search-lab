"""Which unlabelled pictures DINOv2 studies, and how often each is drawn (milestone 4).

Counting every picture the same would let a few long clips and one city dataset decide
what the model learns: colour's 5,802 WiSARD pictures come from 12 clips. So each source
has a fixed share, split between its clips by the square root of their lengths: a long clip
counts for more than a short one, but not in proportion. Equal parts would show the 41
pictures of the shortest clip about 50 times each in 2,000 steps of 32. NOMAD's are
drawn 32 times each, but one holds 160 of the regions that cuts are taken from. The shares
were chosen by looking at samples, before any training.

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
    files: str  # SHA-256 of the sorted lines "path size": refuses a cut-off copy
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


WISARD = {"rgb": 0.40, "thermal": 0.15}  # heat: 2 clips, 4 minutes
PUBLIC = {
    "rgb": {
        # One picture from each of 500 clips: woods, fields, snow, beach.
        "nomad": Source(
            0.25,
            ("nomad/files",),
            500,
            "46deddff579033c1d0e64463e7ca7d18097ba1e788c2015bc4bf045ed1904d33",
            own_clip,
        ),
        "sard": Source(
            0.25,
            ("sard/files/SARD",),  # not Corr: copies with added fog, frost or blur
            1983,
            "4e1f91741d5692697ad41a5aa4e2b1958178a733c226bbb6a6f6cace7226956c",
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
            "39385b9dc63d1226ee64a83129d327c4c7f8c2a9282e9f347ebb5dfaecb2f59d",
            one_clip,
        ),
    },
    "thermal": {
        "pop": Source(
            0.55,
            tuple(
                f"pop/files/POP/{part}/JPEGImages" for part in ("train", "val", "test")
            ),
            8768,
            "dab17d543eaa3185256303a664e2aa6444d18d87118fcb4039d1e1ae27110b23",
            pop_clip,
        ),
        "rgbtdroneperson": Source(
            0.30,
            (
                "rgbtdroneperson/files/train/thermal",
                "rgbtdroneperson/files/val/thermal",
            ),
            6125,
            "c5114189ec6395e12a37ea963506ebc77a731e0fe3f01cd39c76d12e31d424a9",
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
        lines = [f"{path} {(public / path).stat().st_size}" for path in found]
        files = hashlib.sha256("\n".join(lines).encode()).hexdigest()
        if (len(found), files) != (source.count, source.files):
            raise ValueError(
                f"{name}: {len(found)} pictures; {source.count} are pinned, "
                "with their names and sizes"
            )
        clips = [(public / path, source.clip(Path(path).name)) for path in found]
        pictures += shared_out(name, source.share, clips)
    return pictures
