"""DINOv2 learning from pictures without labels (#443)."""

import pytest
import torch
from finetuned_detector.study import (
    Settings,
    Study,
    average_part,
)
from transformers import Dinov2Config, Dinov2Model

SETTINGS = Settings(steps=20, head_steps=4, rank=2, prototypes=32)


@pytest.fixture
def vit():
    torch.manual_seed(0)
    config = Dinov2Config(
        hidden_size=24,
        num_attention_heads=2,
        num_hidden_layers=3,
        image_size=56,
        patch_size=14,
    )
    return Dinov2Model(config).eval()


def cuts(pictures=3):
    torch.manual_seed(1)
    return torch.rand(2 * pictures, 3, 56, 56), torch.rand(8 * pictures, 3, 28, 28)


def build(vit, settings=SETTINGS):
    return Study(vit, settings, average_part(vit, cuts()[0]))


def run(study, steps):
    optimiser = torch.optim.AdamW(study.groups())
    large, small = cuts()
    for step in range(steps):
        study.set_rates(optimiser, step)
        optimiser.zero_grad()
        study.total(study.losses(large, small, step)).backward()
        optimiser.step()
        study.follow(step)


def test_before_any_step_the_result_is_the_original(vit):
    study = build(vit)
    large, _ = cuts()
    result = study.result()
    assert result.state_dict().keys() == vit.state_dict().keys()
    for name, weight in result.state_dict().items():
        assert torch.equal(weight, vit.state_dict()[name]), name
    seen = study.student.eval()(pixel_values=large).last_hidden_state
    assert torch.allclose(seen, vit(pixel_values=large).last_hidden_state, atol=1e-6)


def test_folding_the_added_layers_in_changes_no_answer(vit):
    study = build(vit)
    run(study, 12)
    large, _ = cuts()
    before = study.teacher(pixel_values=large).last_hidden_state
    after = study.result()(pixel_values=large).last_hidden_state
    assert torch.allclose(before, after, atol=1e-5)
    assert not torch.allclose(
        after, vit(pixel_values=large).last_hidden_state, atol=1e-5
    )
