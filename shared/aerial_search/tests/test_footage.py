"""Every place has one job, and a list that mixes jobs is refused (#440)."""

import itertools
import re
from pathlib import Path

import pytest
from aerial_search.data import checksums, footage
from aerial_search.data.footage import check_lists
from aerial_search.data.records import LeakError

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


def test_labels_after_labelling_stops_are_not_usable() -> None:
    clips = footage.read_clips()
    assert clips["210924_FHL_Enterprise_IR_0404"].usable == 216  # the folds' override
    baker = clips["220109_Baker_Enterprise_IR_2"]
    assert (baker.job, baker.labelled, baker.usable) == ("check-up", 609, 0)
    # Labelling stops part of the way through: 149 and 166 pictures are lost.
    assert clips["220109_Baker_Enterprise_IR_1"].usable == 2180 - 149
    assert clips["210924_FHL_Enterprise_VIS_0407"].usable == 1035 - 166


def test_only_baker_ir_1_has_boxes_after_labelling_stops(pictures) -> None:
    """Its last 20 boxed pictures miss a person; elsewhere the boxes end first."""
    boxed = {
        clip: sum(p.boxed for p in pictures[clip] if p.frame >= stop)
        for clip, stop in footage.LABELS_STOP.items()
    }
    assert {clip: n for clip, n in boxed.items() if n} == {
        "220109_Baker_Enterprise_IR_1": 20
    }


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


def _record(image: str, **changes) -> dict:
    record = {
        "site_day": footage.site_day(image),
        "collection_id": image.split("/")[0],
        "frame": int(image.rsplit("_", 1)[1].split(".")[0]),
        "camera": footage.camera_of(image),
        "image": image,
        "size": [640, 512],
        "boxes": [{"x_center": 0.5, "y_center": 0.5, "width": 0.1, "height": 0.1}],
    }
    return record | changes


ERIE_3 = "210417_MtErie_Enterprise_VIS_0003/x_"
ERIE_7 = "210417_MtErie_Enterprise_VIS_0007/x_"
BAKER = "200321_Baker_Phantom_VIS/DJI_0001_"
BAKER_2022 = "220109_Baker_Enterprise_VIS_1/x_"
KAREN = "200402_Karen_Inspire_VIS/x_"
BELLINGHAM = "200505_Bellingham_Mavic_Mini_VIS_0015/x_"


def _round() -> dict[str, list[dict]]:
    return {
        "train": [_record(f"{ERIE_3}{i}.jpeg") for i in range(3)],
        "validation": [_record(f"{ERIE_7}{i}.jpeg") for i in range(3)],
        "test": [_record(f"{BAKER}{i}.jpg") for i in range(3)],
    }


def test_a_sound_round_passes() -> None:
    check_lists(_round(), camera="rgb", test_place="Baker")


@pytest.mark.parametrize(
    ("role", "image", "message"),
    [
        ("train", f"{KAREN}5.jpeg", "a hidden place in the train"),
        ("validation", f"{KAREN}5.jpeg", "a hidden place in the validation"),
        ("train", f"{BELLINGHAM}5.jpg", "learning place in the train"),
        ("train", f"{BAKER}100.jpg", "test place Baker in train"),
        ("validation", f"{BAKER}100.jpg", "test place Baker in validation"),
        # another day at the test place is still the test place
        ("train", f"{BAKER_2022}5.jpg", "test place Baker in train"),
        ("test", f"{ERIE_3}9.jpeg", "not from the test place"),
        # one flight on both sides is refused, however many pictures apart
        ("validation", f"{ERIE_3}263.jpeg", "share flights"),
    ],
)
def test_a_planted_picture_is_refused(role: str, image: str, message: str) -> None:
    lists = _round()
    lists[role].append(_record(image))
    with pytest.raises(LeakError, match=message):
        check_lists(lists, camera="rgb", test_place="Baker")


@pytest.mark.parametrize("image", [f"{KAREN}5.jpeg", f"{BAKER}1.jpg"])
def test_only_learning_places_may_be_unlabelled(image: str) -> None:
    good, bad = (_record(i) for i in (f"{BELLINGHAM}5.jpg", image))
    del good["boxes"], bad["boxes"]
    check_lists({"unlabelled": [good]}, camera="rgb", test_place=None)
    with pytest.raises(LeakError, match="in the unlabelled list"):
        check_lists({"unlabelled": [good, bad]}, camera="rgb", test_place=None)


def test_two_files_of_one_flight_cannot_be_training_and_tuning() -> None:
    first, last = (_record(f"200910_Carnation_FLIR_IR_{n}/x_9.jpg") for n in (3, 7))
    with pytest.raises(LeakError, match="share flights"):
        check_lists(
            {"train": [first], "validation": [last]}, camera="thermal", test_place="FHL"
        )


@pytest.mark.parametrize(
    ("image", "changes", "message"),
    [
        (f"{ERIE_3}9.jpeg", {"site_day": "220109_Baker"}, "site_day"),
        (f"{ERIE_3}9.jpeg", {"frame": 8}, "frame"),
        (f"{ERIE_3}1.jpeg", {}, "twice"),
        ("210417_MtErie_Enterprise_IR_0004/x_9.jpeg", {}, "camera"),
        ("210924_FHL_Enterprise_VIS_0403/x_1.jpg", {}, "not trusted"),
    ],
)
def test_a_malformed_record_is_refused(image, changes, message) -> None:
    lists = _round()
    lists["train"].append(_record(image, **changes))
    with pytest.raises(ValueError, match=message):
        check_lists(lists, camera="rgb", test_place="Baker")


def test_boxes_are_required_with_labels_and_refused_without() -> None:
    labelled = _record(f"{ERIE_3}9.jpeg")
    del labelled["boxes"]
    with pytest.raises(ValueError, match="no boxes field"):
        check_lists({"train": [labelled]}, camera="rgb", test_place="Baker")
    boxed = [_record(f"{BELLINGHAM}5.jpg")]
    with pytest.raises(ValueError, match="boxes in the unlabelled"):
        check_lists({"unlabelled": boxed}, camera="rgb", test_place=None)
    with pytest.raises(ValueError, match="Unknown role"):
        check_lists({"tuning": []}, camera="rgb", test_place="Baker")


def test_a_label_is_refused_from_where_labelling_stops() -> None:
    clip = "220109_Baker_Enterprise_IR_1/x_"
    boxed = _record(f"{clip}2031.jpg")
    before, after = (_record(f"{clip}{n}.jpg", boxes=[]) for n in (2030, 2031))
    check_lists({"train": [before]}, camera="thermal", test_place="FHL")
    for refused in (after, boxed):
        with pytest.raises(ValueError, match="not trusted"):
            check_lists({"train": [refused]}, camera="thermal", test_place="FHL")


@pytest.mark.parametrize("name", [None, "baker", "220109_Baker", "Karen"])
def test_a_wrong_or_missing_test_place_is_refused(name: str | None) -> None:
    """Otherwise the real test place would pass as a training place."""
    lists = {"train": [_record(f"{BAKER}1.jpg")]}
    check_lists(lists, camera="rgb", test_place="final")
    with pytest.raises(ValueError, match="is not one of"):
        check_lists(lists, camera="rgb", test_place=name)


@pytest.mark.parametrize("path", ["../200402_Karen_Inspire_VIS/x_9.jpeg", "/x_9.jpeg"])
def test_a_path_that_leaves_its_clip_is_refused(path: str) -> None:
    lists = _round()
    lists["train"].append(_record(f"{ERIE_3}9.jpeg"))
    lists["train"][-1]["image"] = f"210417_MtErie_Enterprise_VIS_0003/{path}"
    with pytest.raises(ValueError, match="clip/file"):
        check_lists(lists, camera="rgb", test_place="Baker")
