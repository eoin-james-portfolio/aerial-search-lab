"""Every place has one job, and a list that mixes jobs is refused (#440)."""

import itertools
import re
from pathlib import Path

import pytest
from aerial_search.data import checksums, footage

WISARD_ROOT = Path(__file__).resolve().parents[3] / "data" / "raw" / "wisard-full"
# Written out here, not imported, so that a changed table fails this test.
JOBS = {
    "check-up": {"MtErie", "Carnation", "FHL", "Baker"},
    "hidden": {"Karen", "Airfield", "Everson", "Mission"},
    "unlabelled learning": {"SkookumCreek", "Bellingham", "SuddenValley", "Hannegan"},
}


@pytest.fixture(scope="module")
def pictures() -> dict[str, list[footage.Picture]]:
    return footage.pictures_by_clip(checksums.committed_list())


def test_the_committed_clip_list_is_what_the_pinned_files_give(pictures) -> None:
    text = footage.clips_text(footage.clip_table(pictures))
    assert text == footage.CLIPS_FILE.read_text()


def test_every_clip_has_the_job_of_its_place_on_every_date() -> None:
    clips = footage.read_clips().values()
    for clip in clips:
        assert clip.place in JOBS[clip.job], clip.clip
        assert f"_{clip.place}_" in clip.clip
    assert {c.place for c in clips} == set().union(*JOBS.values())
    dates = {c.clip[:6] for c in clips if c.place == "Baker"}
    assert dates == {"200321", "200704", "220109"}


def test_a_missing_label_file_is_not_an_empty_picture() -> None:
    clips = footage.read_clips()
    unlabelled = clips["210924_FHL_Enterprise_VIS_0403"]
    assert (unlabelled.pictures, unlabelled.usable) == (1417, 0)
    partly = clips["210924_FHL_Enterprise_VIS_0126"]
    assert (partly.pictures, partly.labelled, partly.usable) == (1006, 1004, 1004)


def test_empty_labels_that_are_not_trusted_are_not_usable() -> None:
    clips = footage.read_clips()
    assert clips["210924_FHL_Enterprise_IR_0404"].usable == 216  # the folds' override
    baker = clips["220109_Baker_Enterprise_IR_2"]
    assert (baker.job, baker.labelled, baker.usable) == ("check-up", 609, 0)
    # Labelling stops part of the way through: 129 and 166 pictures are lost.
    assert clips["220109_Baker_Enterprise_IR_1"].usable == 2180 - 129
    assert clips["210924_FHL_Enterprise_VIS_0407"].usable == 1035 - 166


def test_no_box_comes_after_the_frame_where_labelling_stops(pictures) -> None:
    for clip, stop in footage.LABELS_STOP.items():
        assert any(p.frame >= stop for p in pictures[clip])
        assert not any(p.boxed for p in pictures[clip] if p.frame >= stop), clip


def test_a_second_copy_of_a_recording_is_the_same_flight() -> None:
    clips = footage.read_clips()
    first, copy = (clips[f"210327_Airfield_FLIR_IR_{n}"] for n in (6, 8))
    assert first.flight == copy.flight


def test_back_to_back_recordings_are_one_flight(pictures) -> None:
    """Clips with a start time in their names share a flight exactly when one
    starts within five seconds of the end of the one before."""
    clips = footage.read_clips()
    days: dict[str, list[tuple[int, int, str]]] = {}
    for name, found in pictures.items():
        match = re.search(r"/(\d{8})_(\d\d)(\d\d)(\d\d)_IR", found[0].image)
        if match:
            day, h, m, s = match.groups()
            start = int(h) * 3600 + int(m) * 60 + int(s)
            # Pictures a second: 7.4 in the 2020 exports, 5 in the 2021 ones.
            rate = 5.0 if day.startswith("2021") else 7.4
            end = start + round((found[-1].frame + 1) / rate)
            days.setdefault(day, []).append((start, end, name))
    assert sum(map(len, days.values())) == 20
    for recordings in days.values():
        recordings.sort()
        for (_, end, a), (start, _, b) in itertools.pairwise(recordings):
            assert (clips[a].flight == clips[b].flight) == (abs(start - end) <= 5), b


def test_names_without_one_camera_are_refused() -> None:
    with pytest.raises(ValueError, match="camera"):
        footage.camera_of("240101_Alpha_1")


@pytest.mark.skipif(not WISARD_ROOT.is_dir(), reason="needs the WiSARD footage")
def test_the_clip_list_names_every_directory_of_the_footage() -> None:
    on_disk = {p.name for p in WISARD_ROOT.iterdir() if any(p.glob("*.jp*g"))}
    assert on_disk == set(footage.read_clips())
