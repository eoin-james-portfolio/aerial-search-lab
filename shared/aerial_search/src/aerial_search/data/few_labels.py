"""The lists of the few-labels test: four rounds, final sets, learning pools (#440).

In a round one check-up place is the test, and the other three supply training
and tuning. The final sets draw on all four. Each camera is on its own. At each
place the flight with the fewest pictures is kept for tuning, in every draw;
training never uses it. A draw shares its pictures evenly over the flights and
takes them at even steps through each flight, so that neighbouring, nearly
equal pictures are not drawn together. The start is random, and the three draws
start a third of a step apart, so that they do not repeat each other's
pictures. Empty pictures are drawn as they come.
"""

from __future__ import annotations

import random
from collections.abc import Mapping, Sequence

from aerial_search.data.footage import (
    CHECK_UP_PLACES,
    LEARNING,
    Picture,
    clip_table,
)

CAMERAS = ("rgb", "thermal")
SEEDS = (7, 8, 9)  # one draw per repeat
TRAIN = 60
TUNING = 100
FINAL = "final"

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


def _shares(count: int, parts: int) -> list[int]:
    return [count // parts + (i < count % parts) for i in range(parts)]


def _all(flights: Flights) -> list[Picture]:
    return [p for found in flights.values() for p in found]
