"""DINOv2 as the backbone of the detector (few-labels milestone 3, #442).

DINOv2 gives one grid of features, a square of 14 pixels each. Four grids are made
from it, as in ViTDet (https://arxiv.org/abs/2203.16527), and Faster R-CNN reads them.
Their steps are 3.5, 7, 14 and 28 pixels. torchvision assumes powers of two: it would
round 3.5 down to 3 when it places anchors, so the finest ones would miss the right of
a tile, and to 4 when it cuts out a box's features. Both are given the exact steps.
"""

from collections.abc import Sequence

import torch
from torch import Tensor, nn
from torchvision.models.detection import FasterRCNN
from torchvision.models.detection.anchor_utils import AnchorGenerator
from torchvision.ops import MultiScaleRoIAlign
from torchvision.ops.poolers import LevelMapper

MODEL = "facebook/dinov2-small"  # 22M weights, Apache 2.0
REVISION = "ed25f3a31f01632728cabb09d1542f84ab7b0056"
PATCH = 14
STEPS = (3.5, 7.0, 14.0, 28.0)
CHANNELS = 256


class Pyramid(nn.Module):
    """Four feature grids from DINOv2's one."""

    out_channels = CHANNELS

    def __init__(self, *, pretrained: bool):
        super().__init__()
        from transformers import Dinov2Config, Dinov2Model

        if pretrained:
            self.vit = Dinov2Model.from_pretrained(MODEL, revision=REVISION)
        else:  # the same shape, untrained: 518-pixel pictures were its last size
            config = Dinov2Config(
                hidden_size=384, num_attention_heads=6, image_size=518
            )
            self.vit = Dinov2Model(config)
        # Stretching these to a tile has no repeatable backward pass on a GPU, and a
        # few labels cannot improve them. The mask token is for unlabelled learning.
        for name, weight in self.vit.embeddings.named_parameters():
            if name in ("position_embeddings", "mask_token"):
                weight.requires_grad_(False)
        width = self.vit.config.hidden_size

        def double() -> nn.Module:
            return nn.ConvTranspose2d(width, width, 2, 2)

        self.scales = nn.ModuleList(
            [
                nn.Sequential(double(), nn.GELU(), double()),
                double(),
                nn.Identity(),
                nn.MaxPool2d(2),
            ]
        )
        self.out = nn.ModuleList(
            nn.Sequential(
                nn.Conv2d(width, CHANNELS, 1),
                nn.Conv2d(CHANNELS, CHANNELS, 3, padding=1),
            )
            for _ in STEPS
        )

    def forward(self, x: Tensor) -> dict[str, Tensor]:
        rows, columns = x.shape[-2] // PATCH, x.shape[-1] // PATCH
        patches = self.vit(pixel_values=x).last_hidden_state[:, 1:]
        grid = patches.transpose(1, 2).reshape(len(x), -1, rows, columns)
        pairs = zip(self.scales, self.out, strict=True)
        return {str(i): out(scale(grid)) for i, (scale, out) in enumerate(pairs)}


class ExactAnchors(AnchorGenerator):
    """Anchors placed at the grids' exact steps."""

    def grid_anchors(self, grid_sizes, strides) -> list[Tensor]:
        device = strides[0][0].device
        exact = [[torch.tensor(step, device=device)] * 2 for step in STEPS]
        return super().grid_anchors(grid_sizes, exact)


def exact_roi_align() -> MultiScaleRoIAlign:
    """torchvision's box pooling, told the scale of each grid."""
    pool = MultiScaleRoIAlign([str(i) for i in range(len(STEPS))], 7, 2)
    pool.scales = [1 / step for step in STEPS]
    pool.map_levels = LevelMapper(2, 5)  # as for the usual steps of 4, 8, 16 and 32
    return pool


def detector(
    *,
    pretrained: bool,
    anchor_sizes: Sequence[Sequence[int]],
    score_floor: float,
    top_k: int,
) -> FasterRCNN:
    """Faster R-CNN on DINOv2 with one person class; only DINOv2 is pretrained."""
    ratios = ((0.5, 1.0, 2.0),) * len(STEPS)
    return FasterRCNN(
        Pyramid(pretrained=pretrained),
        num_classes=2,
        rpn_anchor_generator=ExactAnchors(tuple(map(tuple, anchor_sizes)), ratios),
        box_roi_pool=exact_roi_align(),
        box_score_thresh=score_floor,
        box_detections_per_img=top_k,
        size_divisible=2 * PATCH,  # the coarsest grid needs whole pairs of squares
    )
