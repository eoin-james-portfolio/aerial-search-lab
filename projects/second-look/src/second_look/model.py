"""SigLIP 2's image tower with one linear layer, and LoRA on its attention."""

from __future__ import annotations

import math
from typing import Any

import torch
from torch import nn
from transformers.models.siglip import SiglipVisionModel

from second_look.recipe import Recipe

ARMS = ("frozen", "lora")
ATTENTION = ("q_proj", "k_proj", "v_proj", "out_proj")


class Lora(nn.Module):
    """A frozen linear layer plus a trained low-rank change, 0 at the start
    (Hu et al., 2021, https://arxiv.org/abs/2106.09685)."""

    def __init__(self, base: nn.Linear, rank: int, alpha: float):
        super().__init__()
        self.base, self.scale = base, alpha / rank
        self.down = nn.Parameter(torch.empty(rank, base.in_features))
        self.up = nn.Parameter(torch.zeros(base.out_features, rank))
        nn.init.kaiming_uniform_(self.down, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        change = nn.functional.linear(nn.functional.linear(x, self.down), self.up)
        return self.base(x) + self.scale * change


def load_tower(recipe: Recipe) -> SiglipVisionModel:
    """The pretrained tower in float32. Eager attention: the default one's
    backward pass is not deterministic on CUDA."""
    loaded: Any = SiglipVisionModel.from_pretrained(
        recipe.model,
        revision=recipe.revision,
        dtype=torch.float32,
        attn_implementation="eager",
        output_loading_info=True,
    )
    tower, info = loaded
    if info["missing_keys"] or info["mismatched_keys"]:
        raise ValueError(f"{recipe.model} did not fill every weight: {info}")
    return tower


class SecondLook(nn.Module):
    """uint8 crops (n, 3, 224, 224) to one person logit each."""

    def __init__(self, tower: SiglipVisionModel, arm: str, recipe: Recipe):
        super().__init__()
        if arm not in ARMS:
            raise ValueError(f"arm must be one of {ARMS}, not {arm!r}")
        self.tower = tower.requires_grad_(False).eval()
        if arm == "lora":
            for layer in tower.encoder.layers:
                attention = layer.self_attn
                for name in ATTENTION:
                    base = getattr(attention, name)
                    lora = Lora(base, recipe.lora_rank, recipe.lora_alpha)
                    setattr(attention, name, lora)
        self.head = nn.Linear(tower.config.hidden_size, 1)

    def forward(self, crops: torch.Tensor) -> torch.Tensor:
        pixels = crops.float() / 127.5 - 1  # the model's mean and spread, 0.5
        cuda = crops.device.type == "cuda"
        with torch.autocast(crops.device.type, torch.float16, enabled=cuda):
            features = self.tower(pixel_values=pixels).pooler_output
        # Full precision: half would give many boxes the same score.
        return self.head(features.float()).squeeze(1)

    def trained(self) -> dict[str, torch.Tensor]:
        """A copy of the weights that training changes."""
        return {
            name: p.detach().cpu().clone()
            for name, p in self.named_parameters()
            if p.requires_grad
        }
