"""DINOv2 as the detector's backbone (#442). Nothing is downloaded."""

import pytest
import torch
from finetuned_detector import dinov2
from finetuned_detector.experiment import (
    BaselineRecipe,
    build_model,
    build_optimiser,
    total_loss,
)

ARCH = "fasterrcnn_dinov2_small"


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    return build_model(ARCH, pretrained=False)


@pytest.mark.parametrize("size", [(384, 672), (448, 560)])  # colour, heat tiles
def test_grids_and_anchors_cover_the_whole_tile(model, size):
    tile, _ = model.transform([torch.rand(3, *size)])
    height, width = tile.tensors.shape[-2:]
    with torch.no_grad():
        grids = list(model.backbone(tile.tensors).values())
    anchors = model.rpn.anchor_generator(tile, grids)[0].split(
        [3 * g.shape[-2] * g.shape[-1] for g in grids]
    )
    assert [g.shape[-1] * s for g, s in zip(grids, dinov2.STEPS, strict=True)] == [
        width
    ] * 4
    for level, step in zip(anchors, dinov2.STEPS, strict=True):
        centres = (level[:, :2] + level[:, 2:]) / 2
        assert centres.max(0).values.tolist() == pytest.approx(
            [width - step, height - step], abs=0.51
        )


def test_box_features_are_cut_from_the_right_place(model):
    """A grid that holds each square's own x must give back the box's x."""
    grids = {}
    for name, step in enumerate(dinov2.STEPS):
        x = torch.arange(int(672 / step)) * step  # torchvision counts from corners
        grids[str(name)] = x.expand(1, 256, int(392 / step), -1).clone()
    for left, size in ((500.0, 20.0), (500.0, 160.0)):
        box = torch.tensor([[left, 200.0, left + size, 200.0 + size]])
        cut = model.roi_heads.box_roi_pool(grids, [box], [(384, 672)])
        assert cut.mean().item() == pytest.approx(left + size / 2, abs=0.1)


def test_boxes_come_back_in_the_tiles_own_pixels_and_size(model):
    model.eval()
    with torch.no_grad():
        result = model([torch.rand(3, 384, 672)])[0]
    assert len(result["boxes"])
    assert result["boxes"].min() >= 0
    assert result["boxes"][:, 2].max() <= 672
    assert result["boxes"][:, 3].max() <= 384


def test_a_step_trains_dinov2_slower_and_leaves_its_positions_alone(model):
    recipe = BaselineRecipe(
        arch=ARCH, optimiser="adamw", learning_rate=1e-4, backbone_learning_rate=1e-5
    )
    optimiser = build_optimiser(model, recipe)
    assert [g["lr"] for g in optimiser.param_groups] == [1e-4, 1e-5]
    counted = sum(len(g["params"]) for g in optimiser.param_groups)
    assert counted == sum(p.requires_grad for p in model.parameters())
    before = {n: p.detach().clone() for n, p in model.named_parameters()}
    target = {
        "boxes": torch.tensor([[100.0, 100, 130, 160]]),
        "labels": torch.ones(1, dtype=torch.int64),
    }
    total_loss(model.train(), [torch.rand(3, 384, 672)], [target]).backward()
    optimiser.step()
    moved = {n for n, p in model.named_parameters() if not torch.equal(p, before[n])}
    assert "backbone.vit.encoder.layer.0.mlp.fc1.weight" in moved
    assert "backbone.vit.embeddings.position_embeddings" not in moved


def test_only_dinov2_takes_a_rate_for_its_backbone():
    small = build_model("fasterrcnn_mobilenet_v3_large_fpn", pretrained=False)
    with pytest.raises(ValueError, match="only for a DINOv2"):
        build_optimiser(small, BaselineRecipe(backbone_learning_rate=1e-5))
    kept = build_optimiser(small, BaselineRecipe())
    assert isinstance(kept, torch.optim.SGD)
    assert len(kept.param_groups) == 1
