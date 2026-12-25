"""The boxes a crop is cut around, and where the pixels come from."""

import numpy as np
import pytest
import torch
from second_look import crops
from second_look.recipe import Recipe

OTHER = "210417_MtErie"


def coordinates(width: int, height: int) -> torch.Tensor:
    """An image whose first two channels hold each pixel's x and y."""
    y, x = torch.meshgrid(torch.arange(height), torch.arange(width), indexing="ij")
    return torch.stack([x, y, torch.zeros_like(x)]).to(torch.uint8)


def test_a_crop_is_centred_on_its_box_at_twice_its_longer_side():
    crop = crops.cut(coordinates(200, 100), np.array([100.0, 40, 110, 60]), 2)
    assert crop.shape == (3, 40, 40)
    assert (crop[0, 0, 0], crop[0, 0, -1]) == (85, 124)  # x 85 to 125, centre 105
    assert (crop[1, 0, 0], crop[1, -1, 0]) == (30, 69)


def test_a_crop_beyond_the_frame_is_padded_and_not_moved():
    crop = crops.cut(coordinates(200, 100), np.array([0.0, 80, 10, 100]), 2)
    assert crop.shape == (3, 40, 40)
    assert (crop[:, :, :15] == crops.GREY).all()  # x from -15
    assert (crop[:, 30:] == crops.GREY).all()  # y from 70, the frame ends at 100
    assert (crop[0, 0, 15], crop[1, 0, 15], crop[1, 29, 15]) == (0, 70, 99)


def test_a_large_crop_is_shrunk_and_keeps_its_place():
    crop = crops.cut(coordinates(250, 250), np.array([0.0, 0, 125, 125]), 2)
    assert crop.shape == (3, 224, 224)
    centre = 62.5
    assert crop[0, 112, 112] == pytest.approx(centre, abs=1.5)
    assert crop[1, 112, 112] == pytest.approx(centre, abs=1.5)


def test_which_boxes_teach_what():
    person = np.array([[0.0, 0, 20, 20]])
    boxes = np.array(
        [
            [0.0, 0, 20, 10],  # half of the person: IoU 0.5
            [0, 0, 20, 9],  # partial
            [0, 0, 6, 6],  # IoU 0.09, but wholly inside the person
            [17, 0, 27, 10],  # a sliver: IoU 0.06, but 0.3 of it inside
            [17, 17, 25, 25],  # just touches
            [40, 40, 50, 50],
        ]
    )
    assert crops.kinds(boxes, person, Recipe()).tolist() == [1, -1, -1, -1, 0, 0]
    assert crops.kinds(boxes, np.empty((0, 4)), Recipe()).tolist() == [0] * 6


def test_background_boxes_are_the_size_of_a_person_and_avoid_people(record):
    records = [record(OTHER, "a"), record(OTHER, "b", (40, 20))]
    detected = [np.array([[9.0, 8, 21, 24], [2, 8, 14, 24]]), np.empty((0, 4))]
    boxes, labels = crops.training_boxes(records, detected, Recipe(), 7)
    # Four jittered people and the matching box; the partial box is left out.
    assert labels[0][:5].tolist() == [1] * 5
    assert labels[1][:4].tolist() == [1] * 4
    assert boxes[0][4].tolist() == [9, 8, 21, 24]
    for r, frame, kind in zip(records, boxes, labels, strict=True):
        random = frame[kind == 0]
        truth = crops.record_boxes(r)
        assert (crops.kinds(random, truth, Recipe()) == 0).all()
        size = random[:, 2:] - random[:, :2]
        np.testing.assert_allclose(size, np.tile([12.0, 16], (len(random), 1)))
        assert (crops.kinds(frame[kind == 1], truth, Recipe()) == 1).all()
    assert sum(int((k == 0).sum()) for k in labels) == 2
