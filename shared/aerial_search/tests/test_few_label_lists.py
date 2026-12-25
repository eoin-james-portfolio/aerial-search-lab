"""Few-label lists on disk: pinned, checked on writing and on reading (#440)."""

import hashlib
import json
from pathlib import Path

import pytest
from aerial_search.data import checksums, few_labels, footage
from aerial_search.data.few_labels import load_lists, load_unlabelled, write_lists
from aerial_search.data.records import LeakError, record_boxes
from aerial_search.data.wisard import BoundingBox

BOX = b"0 0.5 0.5 0.1 0.1\n"


def _size(image: str) -> tuple[int, int]:
    return (640, 512) if "_IR_" in image else (1920, 1080)


@pytest.fixture(scope="module")
def source(tmp_path_factory) -> tuple[Path, list[checksums.Entry]]:
    """A thinned copy of the pinned list, with label files made here."""
    root = tmp_path_factory.mktemp("raw")
    entries = []
    pictures = footage.pictures_by_clip(checksums.committed_list())
    for clip, found in pictures.items():
        (root / clip).mkdir()
        for picture in found[::5] if "MtErie" in clip else found[::8]:
            entries.append(checksums.Entry(picture.image, 1, "image"))
            if picture.label:
                text = BOX if picture.boxed else b""
                label = Path(picture.image).with_suffix(".txt")
                (root / label).write_bytes(text)
                digest = hashlib.sha256(text).hexdigest()
                entries.append(checksums.Entry(str(label), len(text), digest))
    return root, entries


@pytest.fixture
def written(source, tmp_path, monkeypatch) -> Path:
    monkeypatch.setattr(few_labels, "PINS_FILE", tmp_path / "pins.tsv")
    root, entries = source
    pins = few_labels.PINS_FILE
    write_lists(root, tmp_path / "out", entries, _size, pins=pins, accept=True)
    return tmp_path / "out"


def _plant(root: Path, target: str, donor: str, **changes) -> None:
    """Add the first record of one list to another, and pin the result."""
    record = json.loads((root / donor).read_text().splitlines()[0]) | changes
    path = root / target
    if target.endswith("unlabelled.jsonl"):
        record.pop("boxes", None)
    path.write_text(path.read_text() + json.dumps(record) + "\n")
    old = few_labels.read_pins(few_labels.PINS_FILE)[target][2]
    new = hashlib.sha256(path.read_bytes()).hexdigest()
    pins = few_labels.PINS_FILE
    pins.write_text(pins.read_text().replace(old, new))


def test_committed_pins_are_what_the_pinned_footage_gives() -> None:
    sets = few_labels.choose(footage.pictures_by_clip(checksums.committed_list()))
    drawn = {
        f"{name}/{file}.jsonl": (len(found), few_labels.picture_hash(found))
        for name, lists in sets.items()
        for file, found in lists.items()
    }
    pins = few_labels.read_pins()
    assert {name: pin[:2] for name, pin in pins.items()} == drawn


def test_lists_load_in_the_format_the_detectors_read(written: Path) -> None:
    lists = load_lists(written, "thermal", "Baker", 7)
    assert [len(lists[r]) for r in ("train", "validation")] == [60, 100]
    assert record_boxes(lists["train"][0]).shape[1] == 4
    every = load_lists(written, "thermal", "Baker", 7, every_label=True)
    assert len(every["train"]) > 60
    assert every["validation"] == lists["validation"]
    assert set(load_lists(written, "rgb", "final", 9)) == {"train", "validation"}
    assert all("boxes" not in r for r in load_unlabelled(written, "rgb"))


@pytest.mark.parametrize(
    ("target", "donor"),
    [
        ("rgb/Baker/train_draw7.jsonl", "rgb/Baker/test.jsonl"),
        ("rgb/Baker/validation_draw7.jsonl", "rgb/Baker/test.jsonl"),
        ("rgb/Baker/train_draw7.jsonl", "rgb/Baker/validation_draw8.jsonl"),
    ],
)
def test_a_planted_leak_is_refused_on_loading(written, target, donor) -> None:
    _plant(written, target, donor)
    with pytest.raises(LeakError):
        load_lists(written, "rgb", "Baker", 7)


def test_a_check_up_place_in_the_learning_list_is_refused(written: Path) -> None:
    _plant(written, "rgb/unlabelled.jsonl", "rgb/Baker/test.jsonl")
    with pytest.raises(LeakError, match="check-up place in the unlabelled"):
        load_unlabelled(written, "rgb")


def test_a_changed_list_is_refused(written: Path) -> None:
    path = written / "rgb/Baker/train_draw7.jsonl"
    path.write_text(path.read_text().replace("0.1", "0.2", 1))
    with pytest.raises(ValueError, match="differs from"):
        load_lists(written, "rgb", "Baker", 7)


@pytest.mark.parametrize(
    ("clip", "name", "file"),
    [
        ("200402_Karen_Inspire_VIS", "rgb/MtErie", "train_all"),
        ("200321_Baker_Phantom_VIS", "rgb", "unlabelled"),
    ],
)
def test_a_wrong_job_stops_the_build(
    source, tmp_path, monkeypatch, clip: str, name: str, file: str
) -> None:
    real = few_labels.choose

    def planted(pictures):
        sets = real(pictures)
        sets[name][file].append(pictures[clip][0])
        return sets

    monkeypatch.setattr(few_labels, "choose", planted)
    root, entries = source
    out = tmp_path / "out"
    with pytest.raises(LeakError):
        write_lists(root, out, entries, _size, pins=tmp_path / "p", accept=True)
    assert not out.exists()


def test_a_drifted_draw_or_label_stops_the_build(source, tmp_path) -> None:
    root, entries = source
    with pytest.raises(ValueError, match="nothing was written"):
        write_lists(root, tmp_path / "out", entries, _size, pins=few_labels.PINS_FILE)
    wrong = [
        checksums.Entry(e.path, e.size, "0" * 64) if e.path.endswith(".txt") else e
        for e in entries
    ]
    with pytest.raises(ValueError, match="differs from the pinned list"):
        write_lists(root, tmp_path / "out", wrong, _size)
    assert not (tmp_path / "out").exists()


def test_a_label_file_that_loses_all_its_boxes_stops_the_build(tmp_path) -> None:
    """A box the loader drops must not turn a person into an empty picture."""
    image = "210417_MtErie_Enterprise_VIS_0003/x_1.jpeg"
    text = b"0 1.5 0.5 0.1 0.1\n"  # outside the picture
    label = (tmp_path / image).with_suffix(".txt")
    label.parent.mkdir()
    label.write_bytes(text)
    picture = footage.Picture(image, 1, hashlib.sha256(text).hexdigest(), True)
    with pytest.raises(ValueError, match="no box is left"):
        few_labels._record(tmp_path, picture, _size)


def test_a_person_boxed_twice_is_kept_once_and_two_people_stay_two() -> None:
    person = BoundingBox(0.5, 0.5, 0.10, 0.2)
    copy = BoundingBox(0.505, 0.5, 0.10, 0.2)  # IoU 0.095 / 0.105 = 0.90
    child = BoundingBox(0.515, 0.5, 0.10, 0.2)  # IoU 0.085 / 0.115 = 0.74
    assert few_labels._overlap(person, copy) == pytest.approx(0.095 / 0.105)
    assert few_labels.one_box_each([person, copy, person]) == [person]
    assert few_labels.one_box_each([person, child]) == [person, child]
    assert few_labels._overlap(person, BoundingBox(0.9, 0.5, 0.1, 0.2)) == 0
    # A shift by a share d of the width gives an overlap of (1 - d) / (1 + d).
    above, below = (BoundingBox(0.5 + d, 0.5, 0.10, 0.2) for d in (0.0105, 0.0117))
    assert few_labels._overlap(person, above) == pytest.approx(0.81, abs=0.001)
    assert few_labels._overlap(person, below) == pytest.approx(0.79, abs=0.001)
    assert few_labels.one_box_each([person, above]) == [person]
    assert few_labels.one_box_each([person, below]) == [person, below]
