"""The cuts of a picture that DINOv2 studies (few-labels milestone 4, #443).

Sizes, colours and blur are those of DINOv2's released settings, except that nothing is
inverted: in a heat picture that would turn warm into cold. Each cut comes from one
small region, so a person has about the size that the detector sees: colour at full
resolution, heat enlarged twice.
"""

from collections.abc import Sequence
from pathlib import Path

import torch
from torch import Tensor
from torch.utils.data import Dataset
from torchvision.io import ImageReadMode, decode_image
from torchvision.transforms import v2

REGION = {"rgb": 320, "thermal": 160}  # pixels a side
LARGE, SMALL = 224, 98  # whole patches of 14; DINOv2's 96 is for patches of 16
MEAN, SPREAD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)  # as the detector's


class Cuts(Dataset):
    """Two large and eight small cuts of a random region of one picture."""

    def __init__(self, paths: Sequence[Path], camera: str):
        self.paths = paths
        self.region = v2.RandomCrop(REGION[camera], pad_if_needed=True)
        self.colours = v2.Compose(
            [
                v2.RandomApply([v2.ColorJitter(0.4, 0.4, 0.2, 0.1)], 0.8),
                v2.RandomGrayscale(0.2),
            ]
        )
        self.blur = v2.GaussianBlur(9, (0.1, 2.0))
        self.normalise = v2.Normalize(MEAN, SPREAD)

    def __len__(self) -> int:
        return len(self.paths)

    def cut(self, region: Tensor, size: int, part: tuple[float, float], blur: float):
        view = v2.RandomResizedCrop(size, part, antialias=True)(region)
        view = self.colours(v2.RandomHorizontalFlip()(view))
        if torch.rand(()) < blur:
            view = self.blur(view)
        return self.normalise(view.float() / 255)

    def __getitem__(self, index: int) -> tuple[list[Tensor], list[Tensor]]:
        region = self.region(
            decode_image(str(self.paths[index]), mode=ImageReadMode.RGB)
        )
        large = [self.cut(region, LARGE, (0.32, 1.0), blur) for blur in (1.0, 0.1)]
        small = [self.cut(region, SMALL, (0.05, 0.32), 0.5) for _ in range(8)]
        return large, small


def together(rows: list[tuple[list[Tensor], list[Tensor]]]) -> tuple[Tensor, Tensor]:
    """Every picture's first cut, then every second one, and so on."""
    large, small = (
        torch.stack([row[kind][k] for k in range(len(rows[0][kind])) for row in rows])
        for kind in (0, 1)
    )
    return large, small
