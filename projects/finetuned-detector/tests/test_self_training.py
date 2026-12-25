"""Arm C of milestone 05: what the labeller's boxes may teach the student."""

import numpy as np
import pytest
import torch
from finetuned_detector import experiment as be
from finetuned_detector import self_training as st
from finetuned_detector.frames import TiledTrainSet
from PIL import Image

KEPT, DOUBT = [0.0, 0.0, 32.0, 32.0], [64.0, 64.0, 192.0, 192.0]


@pytest.fixture
def model():
    torch.manual_seed(0)
    arch = "fasterrcnn_mobilenet_v3_large_fpn"
    model = be.build_model(arch, pretrained=False, anchor_sizes=be.ANCHORS[arch])
    st.ignore_doubtful(model)
    model.train()
    return model


def target(doubtful: bool) -> dict:
    found = {"boxes": torch.tensor([KEPT]), "labels": torch.ones(1, dtype=torch.int64)}
    return found | ({"doubtful": torch.tensor([DOUBT])} if doubtful else {})


def test_a_doubtful_region_adds_no_rpn_loss(model):
    # On the kept box, far from both, and a small anchor inside the region
    # (IoU 0.02 with it).
    anchors = torch.tensor([KEPT, [200.0, 200.0, 232.0, 232.0], [90, 90, 108, 108]])

    def loss(logit: float, doubtful: bool) -> float:
        labels, matched = model.rpn.assign_targets_to_anchors(
            [anchors], [target(doubtful)]
        )
        regression = model.rpn.box_coder.encode(matched, [anchors])
        objectness = torch.tensor([[0.0], [0.0], [logit]])
        deltas = torch.zeros(3, 4)
        return model.rpn.compute_loss(objectness, deltas, labels, regression)[0].item()

    assert loss(5.0, True) == loss(-5.0, True)
    assert loss(5.0, False) != loss(-5.0, False)


def test_a_doubtful_region_adds_no_second_stage_loss(model):
    features = {str(k): torch.randn(1, 256, 32, 32) for k in (0, 1, "pool")}
    outside, inside = [200.0, 200.0, 240.0, 240.0], [90.0, 90.0, 110.0, 110.0]

    def loss(proposals: list, doubtful: bool) -> float:
        _, losses = model.roi_heads(
            features,
            [torch.tensor(proposals)],
            [(256, 256)],
            [target(doubtful)],
        )
        return losses["loss_classifier"].item()

    without = loss([outside], False)
    assert loss([outside, inside], True) == pytest.approx(without, abs=1e-6)
    assert loss([outside, inside], False) != pytest.approx(without, abs=1e-3)


def test_small_regions_without_a_box_are_unknown_when_asked(model):
    # On a small kept box; then 32 px and just over, far from it.
    small = torch.tensor([0.0, 0.0, 16.0, 16.0])
    regions = torch.stack(
        [
            small,
            torch.tensor([200.0, 200, 232, 232]),
            torch.tensor([200.0, 200, 233, 232]),
        ]
    )
    known = {"boxes": small[None], "labels": torch.ones(1, dtype=torch.int64)}
    unknown = known | {"unknown_up_to": torch.tensor(32.0)}
    seen: list = []
    assign = model.roi_heads.assign_targets_to_proposals

    def spy(*args):
        matched, found = assign(*args)
        seen[:] = [f.tolist()[:3] for f in found]
        return matched, found

    model.roi_heads.assign_targets_to_proposals = spy
    pair = [known, unknown]  # each image follows its own target
    anchors, _ = model.rpn.assign_targets_to_anchors([regions] * 2, pair)
    model.roi_heads.select_training_samples([regions] * 2, pair)
    assert [a.tolist() for a in anchors] == [[1, 0, 0], [1, -1, 0]]
    assert seen == [[1, 0, 0], [1, -1, 0]]


def test_boxes_split_at_the_cutoff_and_a_box_inside_a_better_one_is_doubtful():
    boxes = [
        [0, 0, 10, 10],  # below the cutoff
        [20, 0, 40, 20],  # kept
        [30, 0, 45, 20],  # two thirds inside the higher box: demoted
        [50, 0, 60, 10],  # below the floor: ignored altogether
        [70, 0, 90, 20],  # half inside the next, not more: both kept
        [80, 0, 100, 20],
    ]
    scores = [0.3, 0.95, 0.9, 0.04, 0.85, 0.8]
    kept, doubtful, demoted = st.split_boxes(boxes, scores, 0.8)
    assert kept.tolist() == [boxes[1], boxes[4], boxes[5]]
    assert sorted(doubtful.tolist()) == [boxes[0], boxes[2]]
    assert demoted == 1


def record(tmp_path, name: str, boxes: list) -> dict:
    Image.fromarray(np.zeros((64, 128, 3), dtype="u1")).save(tmp_path / name)
    return {"image": name, "size": [128, 64], "boxes": boxes}


def test_each_batch_is_half_labelled_and_self_tiles_hold_a_kept_box(tmp_path):
    spec = be.TileSpec((64, 64), 0, 0.5, 1.0)
    box = {"x_center": 0.25, "y_center": 0.5, "width": 0.1, "height": 0.2}
    labelled = TiledTrainSet(
        [record(tmp_path, f"l{k}.png", [box]) for k in range(3)], tmp_path, spec, 7
    )
    # A kept box in the left tile; doubtful ones across both tiles and on the right.
    found = (
        np.array([[10.0, 10.0, 20.0, 20.0]]),
        np.array([[50.0, 30.0, 80.0, 40.0], [100.0, 30.0, 110.0, 40.0]]),
    )
    unlabelled = [record(tmp_path, f"u{k}.png", []) for k in range(3)]
    train = st.SelfTrainSet(labelled, unlabelled, [found] * 3)
    assert len(train) == len(labelled) + 3  # one tile per frame, not the right one
    assert "doubtful" not in train[0][1]
    own = train[len(labelled)][1]
    assert own["boxes"].tolist() == [[10, 10, 20, 20]]
    assert own["doubtful"].tolist() == [[50, 30, 64, 40]]  # clipped to the tile
    assert "unknown_up_to" not in own
    twice = TiledTrainSet(
        labelled.records, tmp_path, be.TileSpec((64, 64), 0, 0.5, 1.0, zoom=2), 7
    )
    train_x2 = st.SelfTrainSet(twice, unlabelled, [found] * 3, small_unknown=True)
    assert "unknown_up_to" not in train_x2[0][1]  # labelled tiles teach as before
    assert train_x2[len(twice)][1]["unknown_up_to"] == 64  # 32 source pixels
    batches = list(train.batches(4, 6, 7))
    assert all(sum(i < len(labelled) for i in b) == 2 and len(b) == 4 for b in batches)
    assert list(train.batches(4, 6, 7, start=4)) == batches[4:]
    with pytest.raises(ValueError, match="even"):
        train.batches(5, 6, 7)
    with pytest.raises(ValueError, match="tiles"):
        train.batches(8, 6, 7)
