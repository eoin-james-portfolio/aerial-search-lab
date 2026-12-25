"""The few-label draws and the rounds hold what milestone 1 fixes (#440)."""

import itertools
from collections import Counter

import pytest
from aerial_search.data import checksums, few_labels, footage
from aerial_search.data.few_labels import CAMERAS, SEEDS

PLACES = ("MtErie", "Carnation", "FHL", "Baker")


@pytest.fixture(scope="module")
def sets() -> dict[str, few_labels.Lists]:
    return few_labels.choose(footage.pictures_by_clip(checksums.committed_list()))


def _places(pictures: list[footage.Picture]) -> Counter:
    return Counter(footage.place_of(p.image) for p in pictures)


@pytest.mark.parametrize("camera", CAMERAS)
def test_every_draw_has_the_agreed_size_and_places(sets, camera: str) -> None:
    for name in (*PLACES, "final"):
        others = [p for p in PLACES if p != name]
        for seed in SEEDS:
            train = sets[f"{camera}/{name}"][f"train_draw{seed}"]
            tuning = sets[f"{camera}/{name}"][f"validation_draw{seed}"]
            assert _places(train) == dict.fromkeys(others, 60 // len(others))
            assert set(_places(tuning)) == set(others)
            assert max(_places(tuning).values()) <= 34
            assert (len(set(train)), len(set(tuning))) == (60, 100)
            assert all(p.usable for p in (*train, *tuning))


def test_draws_use_every_training_flight_and_keep_pictures_apart(sets) -> None:
    clips = footage.read_clips()
    for name, lists in sets.items():
        for file, pictures in lists.items():
            if "draw" not in file:
                continue
            for a, b in itertools.pairwise(pictures):
                if a.clip == b.clip:
                    assert b.frame - a.frame >= (5 if "validation" in file else 25)
            if file.startswith("train") and "/" in name:
                every = {
                    c.flight
                    for c in clips.values()
                    if c.usable
                    and c.place in _places(pictures)
                    and c.camera == name.split("/")[0]
                }
                tuning = lists[file.replace("train", "validation")]
                held = {clips[p.clip].flight for p in tuning}
                assert {clips[p.clip].flight for p in pictures} == every - held


def test_the_three_draws_differ(sets) -> None:
    for name in (f"{c}/{p}" for c in CAMERAS for p in (*PLACES, "final")):
        for role in ("train", "validation"):
            for a, b in itertools.combinations(SEEDS, 2):
                first, second = (set(sets[name][f"{role}_draw{s}"]) for s in (a, b))
                assert len(first & second) <= 3, (name, role, a, b)


def test_the_test_list_is_every_usable_picture_of_the_place(sets) -> None:
    for camera in CAMERAS:
        for place in PLACES:
            usable = sum(
                c.usable
                for c in footage.read_clips().values()
                if (c.place, c.camera) == (place, camera)
            )
            assert len(sets[f"{camera}/{place}"]["test"]) == usable


def test_one_flight_or_too_few_pictures_stop_the_draw() -> None:
    clip = "210417_MtErie_Enterprise_VIS_0003"
    found = [footage.Picture(f"{clip}/x_{i}.jpeg", i, "sha", True) for i in range(3)]
    with pytest.raises(ValueError, match="need two flights"):
        few_labels.flights_of({clip: found}, "MtErie", "rgb")
    with pytest.raises(ValueError, match="4 pictures wanted, 3 usable"):
        few_labels.draw({clip: found}, 4, "x", 7)
