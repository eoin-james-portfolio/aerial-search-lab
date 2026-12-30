"""DINOv2 as the detector's backbone (#442). Nothing is downloaded."""

from types import SimpleNamespace
from typing import Any

import pytest
import torch
from finetuned_detector import dinov2
from finetuned_detector.experiment import (
    BaselineRecipe,
    build_model,
    build_optimiser,
    total_loss,
)
from torchvision.ops import MultiScaleRoIAlign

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
    ] * 5
    for level, step in zip(anchors, dinov2.STEPS, strict=True):
        centres = (level[:, :2] + level[:, 2:]) / 2
        assert centres.max(0).values.tolist() == pytest.approx(
            [width - step, height - step], abs=0.51
        )


def test_each_square_lands_at_its_own_row_and_column(model, monkeypatch):
    """Stand-in features hold each square's row and column behind a class token."""
    rows, columns = torch.meshgrid(torch.arange(28), torch.arange(48), indexing="ij")
    squares = torch.zeros(1, 1 + 28 * 48, 384)
    squares[0, 0] = -1  # the class token
    squares[0, 1:, 0], squares[0, 1:, 1] = rows.flatten(), columns.flatten()
    pyramid = model.backbone
    seen = SimpleNamespace(last_hidden_state=squares)
    monkeypatch.setattr(pyramid.vit, "forward", lambda **_: seen)
    grids = []
    hook = pyramid.scales[2].register_forward_hook(lambda *a: grids.append(a[2]))
    with torch.no_grad():
        pyramid(torch.zeros(1, 3, 392, 672))
    hook.remove()
    assert torch.equal(grids[0][0, 0], rows.float())
    assert torch.equal(grids[0][0, 1], columns.float())


def test_dinov2_gets_the_colours_it_was_trained_on(model):
    assert model.transform.image_mean == [0.485, 0.456, 0.406]
    assert model.transform.image_std == [0.229, 0.224, 0.225]
    assert model.backbone.vit.config._attn_implementation == "eager"


def test_recomputing_blocks_leaves_the_gradients_the_same():
    torch.manual_seed(0)
    pyramid = dinov2.Pyramid(pretrained=False).train()
    calls = []
    first: Any = pyramid.vit.encoder.layer[0].norm1
    first.register_forward_pre_hook(lambda *_: calls.append(1))
    tiles = torch.rand(2, 3, 112, 112)

    def gradients() -> list[torch.Tensor]:
        pyramid.zero_grad()
        calls.clear()
        torch.stack(
            [g.square().mean() for g in pyramid(tiles).values()]
        ).sum().backward()
        return [p.grad.clone() for p in pyramid.vit.parameters() if p.grad is not None]

    recomputed = gradients()
    assert len(calls) == 2  # once forward, once again for the backward pass
    pyramid.vit.activation_checkpointing_disable()
    stored = gradients()
    assert len(calls) == 1
    assert len(stored) == len(recomputed) > 100
    assert all(torch.equal(a, b) for a, b in zip(stored, recomputed, strict=True))


def test_box_features_are_cut_from_the_right_place(model):
    """A grid that holds each square's own x must give back the box's x."""
    grids = {}
    for name, step in enumerate(dinov2.POOLED):
        x = torch.arange(int(672 / step)) * step  # torchvision counts from corners
        grids[str(name)] = x.expand(1, 256, int(392 / step), -1).clone()
    for left, size in ((500.0, 20.0), (500.0, 160.0)):
        box = torch.tensor([[left, 200.0, left + size, 200.0 + size]])
        cut = model.roi_heads.box_roi_pool(grids, [box], [(384, 672)])
        assert cut.mean().item() == pytest.approx(left + size / 2, abs=0.1)


def test_boxes_are_cut_out_as_torchvision_does(model):
    """Same features and gradients, with a tile without boxes and boxes at the edge."""
    pool = model.roi_heads.box_roi_pool
    theirs_pool = MultiScaleRoIAlign(pool.featmap_names, 7, 2)
    theirs_pool.scales, theirs_pool.map_levels = pool.scales, pool.map_levels
    torch.manual_seed(0)
    corners = [torch.rand(n, 2) * 200 for n in (40, 0, 25)]
    boxes = [torch.cat([c, c + 5 + torch.rand(len(c), 2) * 180], 1) for c in corners]
    large = torch.tensor([[0.0, 0, 300, 300], [0, 0, 672, 384], [670, 382, 672, 384]])
    boxes[2] = torch.cat([boxes[2], large])
    boxes = [b.double() for b in boxes]  # so that rounding cannot hide a difference
    grids = {
        str(i): torch.rand(3, 8, int(392 / s), int(672 / s)).double().requires_grad_()
        for i, s in enumerate(dinov2.STEPS)
    }
    results = []
    for cutter in (pool, theirs_pool):
        cut = cutter(grids, boxes, [(384, 672)] * 3)
        weights = torch.arange(cut.numel()).reshape(cut.shape) / cut.numel()
        used = [grids[name] for name in pool.featmap_names]
        results.append([cut, *torch.autograd.grad((cut * weights).sum(), used)])
    assert len(results[0][0]) == 68
    for ours, theirs in zip(*results, strict=True):
        assert theirs.abs().sum() > 0
        torch.testing.assert_close(ours, theirs)


def test_predicting_cuts_out_the_same_features_as_training(model, monkeypatch):
    """Predicting takes torchvision's own path, which training cannot repeat."""
    grids = {
        str(i): torch.rand(2, 256, int(392 / s), int(672 / s))
        for i, s in enumerate(dinov2.STEPS)
    }
    some = [[100.0, 100, 110, 125], [0, 0, 600, 380], [670, 382, 672, 384]]
    boxes = [torch.tensor(some)] * 2
    usual, calls = MultiScaleRoIAlign.forward, []
    monkeypatch.setattr(
        MultiScaleRoIAlign, "forward", lambda *a: calls.append(1) or usual(*a)
    )
    pool = model.roi_heads.box_roi_pool
    training = pool(grids, boxes, [(384, 672)] * 2)
    assert not calls
    with torch.no_grad():
        predicting = pool(grids, boxes, [(384, 672)] * 2)
    assert calls
    torch.testing.assert_close(training, predicting, atol=1e-4, rtol=0)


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


@pytest.mark.parametrize(
    "left_out", ["optimiser", "learning_rate", "backbone_learning_rate"]
)
def test_dinov2_refuses_the_small_detectors_settings(model, left_out):
    flags: dict[str, Any] = {"optimiser": "adamw", "learning_rate": 1e-4}
    flags |= {"backbone_learning_rate": 1e-5}
    del flags[left_out]
    with pytest.raises(ValueError, match="DINOv2 needs"):
        build_optimiser(model, BaselineRecipe(arch=ARCH, **flags))


def test_only_dinov2_takes_a_rate_for_its_backbone():
    small = build_model("fasterrcnn_mobilenet_v3_large_fpn", pretrained=False)
    with pytest.raises(ValueError, match="only for a DINOv2"):
        build_optimiser(small, BaselineRecipe(backbone_learning_rate=1e-5))
    kept = build_optimiser(small, BaselineRecipe())
    assert isinstance(kept, torch.optim.SGD)
    assert len(kept.param_groups) == 1
