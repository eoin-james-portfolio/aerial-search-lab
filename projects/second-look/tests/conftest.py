"""A labelled frame and a tower small enough to train in a test."""

from collections.abc import Callable
from typing import Any

import pytest
import torch
from transformers.models.siglip import SiglipVisionConfig, SiglipVisionModel


def _record(site: str, name: str, corner=(8, 8)) -> dict:
    x, y = corner[0] + 6, corner[1] + 8  # a person of 12 x 16 px
    box = {"x_center": x / 64, "y_center": y / 48, "width": 12 / 64, "height": 1 / 3}
    return {
        "site_day": site,
        "collection_id": f"{site}_Enterprise_1",
        "camera": "thermal",
        "image": f"{site}_Enterprise_IR_1/{name}.jpg",
        "size": [64, 48],
        "boxes": [box],
    }


def _tiny_tower(_: object = None) -> SiglipVisionModel:
    sizes: dict[str, Any] = {"hidden_size": 8, "intermediate_size": 8}
    sizes |= {"num_hidden_layers": 1, "num_attention_heads": 2, "patch_size": 56}
    sizes |= {"attn_implementation": "eager"}
    config = SiglipVisionConfig(**sizes)
    torch.manual_seed(0)
    return SiglipVisionModel(config)


@pytest.fixture
def record() -> Callable[..., dict]:
    """A 64 x 48 frame with one person of 12 x 16 px at `corner`."""
    return _record


@pytest.fixture
def tiny_tower() -> Callable[..., SiglipVisionModel]:
    return _tiny_tower
