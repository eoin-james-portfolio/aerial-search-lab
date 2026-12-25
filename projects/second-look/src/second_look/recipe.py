"""The fixed settings of the second look, written before any run (milestone 06)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Recipe:
    # Apache-2.0. The image tower is ViT-B/16 at 224 px.
    model: str = "google/siglip2-base-patch16-224"
    revision: str = "75de2d55ec2d0b4efc50b3e9ad70dba96a7b2fa2"
    # The boxes: `tools/merge_rule.py` chose the merge on validation frames.
    merge_iou: float = 0.1
    context: float = 2.0  # crop side, in longer sides of the box
    # The crops trained on. A box between the two limits is left out.
    positive_iou: float = 0.5  # with a labelled person, at least
    negative_iou: float = 0.1  # with every labelled person, under
    inside: float = 0.25  # nor more than this share of it inside one person
    copies: int = 4  # jittered crops of each labelled person
    shift: float = 0.1  # jitter: centre, in box sides, either way
    stretch: float = 1.25  # jitter: each side, times or divided by up to this
    # Random boxes per wrong detector box; at least one per labelled person.
    background: float = 1 / 3
    # Training: half of each batch is people.
    batch_size: int = 64
    steps: int = 1000
    warmup_steps: int = 50
    eval_every: int = 200
    head_lr: float = 1e-3
    lora_lr: float = 1e-4
    weight_decay: float = 0.01
    lora_rank: int = 8
    lora_alpha: float = 16.0
    # The share of the crop score in the final score; 0 is the detector alone.
    weights: tuple[float, ...] = (0.0, 0.25, 0.5, 0.75, 1.0)
