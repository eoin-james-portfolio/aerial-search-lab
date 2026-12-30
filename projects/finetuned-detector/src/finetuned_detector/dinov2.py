"""DINOv2 as the backbone of the detector (few-labels milestone 3, #442).

DINOv2 gives one grid of features, a square of 14 pixels each. Four grids are made
from it, as in ViTDet (https://arxiv.org/abs/2203.16527), with steps of 3.5, 7, 14 and
28 pixels. A fifth, at 56, only proposes boxes, for people over about 100 pixels. torchvision assumes powers of two: it would
round 3.5 down to 3 when it places anchors, so the finest ones would miss the right of
a tile, and to 4 when it cuts out a box's features. Both are given the exact steps.
"""

import hashlib
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn.functional import max_pool2d
from torchvision.models.convnext import LayerNorm2d
from torchvision.models.detection import FasterRCNN
from torchvision.models.detection.anchor_utils import AnchorGenerator
from torchvision.ops import MultiScaleRoIAlign
from torchvision.ops.poolers import LevelMapper

MODEL = "facebook/dinov2-small"  # 22M weights, Apache 2.0
REVISION = "ed25f3a31f01632728cabb09d1542f84ab7b0056"
PATCH = 14
STEPS = (3.5, 7.0, 14.0, 28.0, 56.0)
POOLED = STEPS[:4]  # the grids a box's features are cut from
CHANNELS = 256


def read_study(folder: Path, camera: str, seed: int, *, scratch: bool) -> dict:
    """What a detector's record says of the study run it starts from (milestone 4).

    Refused: another camera or repeat, another first model, weights that are not the
    ones the study run recorded, and, for a normal run, uncommitted study code.
    """
    study = json.loads((folder / "study.json").read_text())
    weights = (folder / "dinov2/model.safetensors").read_bytes()
    wanted = {
        "camera": camera,
        "seed": seed,
        "model": [MODEL, REVISION],
        "weights_sha256": hashlib.sha256(weights).hexdigest(),
    }
    wrong = {k: study.get(k) for k, v in wanted.items() if study.get(k) != v}
    if wrong:
        raise ValueError(f"{folder} is not the study run this one needs: {wrong}")
    if study["commit"].endswith("-dirty") and not scratch:
        raise ValueError(f"{folder} was made by uncommitted code")
    kept = ("camera", "seed", "commit", "settings", "batch", "weights_sha256")
    return {k: study[k] for k in kept}


class Pyramid(nn.Module):
    """Five feature grids from DINOv2's one."""

    out_channels = CHANNELS

    def __init__(self, *, pretrained: bool):
        super().__init__()
        from transformers import Dinov2Config, Dinov2Model

        # Eager attention: the default one's backward pass is not repeatable on CUDA.
        if pretrained:
            loaded: Any = Dinov2Model.from_pretrained(
                MODEL,
                revision=REVISION,
                dtype=torch.float32,
                attn_implementation="eager",
                output_loading_info=True,
            )
            self.vit, info = loaded
            if info["missing_keys"] or info["mismatched_keys"]:
                raise ValueError(f"{MODEL} did not fill every weight: {info}")
        else:  # the same shape, untrained: 518-pixel pictures were its last size
            shape: dict[str, Any] = {"hidden_size": 384, "num_attention_heads": 6}
            shape |= {"image_size": 518, "attn_implementation": "eager"}
            config = Dinov2Config(**shape)
            self.vit = Dinov2Model(config)
        # Recompute each block in the backward pass: storing all twelve blocks' attention
        # for 8 tiles does not fit a 16 GB GPU. The gradients are the same.
        self.vit.activation_checkpointing_enable({"use_reentrant": False})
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
                LayerNorm2d(CHANNELS),
                nn.Conv2d(CHANNELS, CHANNELS, 3, padding=1),
                LayerNorm2d(CHANNELS),
            )
            for _ in POOLED
        )

    def load_study(self, folder: Path) -> None:
        """Replace DINOv2's weights by those of a study run."""
        from transformers import Dinov2Model

        loaded: Any = Dinov2Model.from_pretrained(
            folder / "dinov2", dtype=torch.float32, output_loading_info=True
        )
        vit, info = loaded
        if any(info[k] for k in ("missing_keys", "unexpected_keys", "mismatched_keys")):
            raise ValueError(f"{folder} did not fill every weight: {info}")
        self.vit.load_state_dict(vit.state_dict())

    def forward(self, x: Tensor) -> dict[str, Tensor]:
        # Half precision is over four times as fast on a T4. It is used for predicting
        # only, and not after the grids: it rounds a box's place to half a pixel.
        half = x.is_cuda and not torch.is_grad_enabled()
        with torch.autocast("cuda", torch.float16, enabled=half):
            return {name: grid.float() for name, grid in self.grids(x).items()}

    def grids(self, x: Tensor) -> dict[str, Tensor]:
        rows, columns = x.shape[-2] // PATCH, x.shape[-1] // PATCH
        patches = self.vit(pixel_values=x).last_hidden_state[:, 1:]
        grid = patches.transpose(1, 2).reshape(len(x), -1, rows, columns)
        pairs = zip(self.scales, self.out, strict=True)
        grids = [out(scale(grid)) for scale, out in pairs]
        grids.append(max_pool2d(grids[-1], 1, 2))
        return {str(i): one for i, one in enumerate(grids)}


class ExactAnchors(AnchorGenerator):
    """Anchors placed at the grids' exact steps."""

    def grid_anchors(self, grid_sizes, strides) -> list[Tensor]:
        device = strides[0][0].device
        exact = [[torch.tensor(step, device=device)] * 2 for step in STEPS]
        return super().grid_anchors(grid_sizes, exact)


def shares(start: Tensor, end: Tensor, squares: int, points: int, size: int) -> Tensor:
    """How much each of a grid's `size` rows (or columns) adds to each output square.

    A square averages `points` places along its side, and each place blends the two
    rows around it. Places past the end of the grid add nothing.
    """
    step = (end - start).clamp(min=1) / squares
    places = (torch.arange(squares * points, device=start.device) + 0.5) / points
    at = start[:, None] + places * step[:, None]
    apart = at.clamp(0, size - 1)[..., None] - torch.arange(size, device=start.device)
    share = (1 - apart.abs()).clamp(min=0) * (at <= size)[..., None]
    return share.unflatten(1, (squares, points)).mean(2)


class ExactRoIAlign(MultiScaleRoIAlign):
    """torchvision's box pooling, as two matrix products a tile while training.

    The result is that of torchvision's usual version, which predicting uses. Its
    repeatable version asks for over 3 GB in the backward pass for 8 tiles, is slower,
    and differs for tiny boxes at the far edges: it repeats the edge there.
    """

    def forward(self, x, boxes, image_shapes) -> Tensor:
        if not torch.is_grad_enabled():  # predicting: the usual version is faster
            return super().forward(x, boxes, image_shapes)
        scales, map_levels = self.scales, self.map_levels
        assert scales is not None  # both are set by exact_roi_align
        assert map_levels is not None
        side, points = self.output_size[0], self.sampling_ratio
        cut = []
        for tile, own in enumerate(boxes):
            levels = map_levels([own])
            parts, order = [], []
            for level, (name, scale) in enumerate(
                zip(self.featmap_names, scales, strict=True)
            ):
                grid = x[name][tile]  # channels, rows, columns
                chosen = torch.where(levels == level)[0]
                left, top, right, bottom = (own[chosen] * scale).unbind(1)
                rows = shares(top, bottom, side, points, grid.shape[1])
                columns = shares(left, right, side, points, grid.shape[2])
                # Channels, rows, boxes and output columns; then the rows of each box.
                wide = grid @ columns.flatten(0, 1).T
                wide = wide.unflatten(2, (len(chosen), side)).permute(2, 1, 0, 3)
                high = rows @ wide.flatten(2)
                parts.append(high.unflatten(2, (-1, side)).transpose(1, 2))
                order.append(chosen)
            cut.append(torch.cat(parts)[torch.cat(order).argsort()])
        return torch.cat(cut)


def exact_roi_align() -> MultiScaleRoIAlign:
    """torchvision's box pooling, told the scale of each grid."""
    pool = ExactRoIAlign([str(i) for i in range(len(POOLED))], 7, 2)
    pool.scales = [1 / step for step in POOLED]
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
        size_divisible=int(STEPS[-1]),
    )
