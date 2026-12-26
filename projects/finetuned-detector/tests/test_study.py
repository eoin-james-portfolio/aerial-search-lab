"""DINOv2 learning from pictures without labels (#443)."""

import pytest
import torch
from finetuned_detector.study import (
    Settings,
    Study,
    Target,
    crowding,
    drift,
    hide,
    mismatch,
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
    study = Study(vit, SETTINGS)
    large, _ = cuts()
    result = study.result()
    assert result.state_dict().keys() == vit.state_dict().keys()
    for name, weight in result.state_dict().items():
        assert torch.equal(weight, vit.state_dict()[name]), name
    seen = study.student.eval()(pixel_values=large).last_hidden_state
    assert torch.allclose(seen, vit(pixel_values=large).last_hidden_state, atol=1e-6)


def test_folding_the_added_layers_in_changes_no_answer(vit):
    study = Study(vit, SETTINGS)
    run(study, 12)
    large, _ = cuts()
    before = study.teacher(pixel_values=large).last_hidden_state
    after = study.result()(pixel_values=large).last_hidden_state
    assert torch.allclose(before, after, atol=1e-5)
    assert not torch.allclose(
        after, vit(pixel_values=large).last_hidden_state, atol=1e-5
    )


def test_only_the_planned_weights_move(vit):
    study = Study(vit, SETTINGS)
    run(study, 12)
    now = study.result().state_dict()
    moved = {n for n, w in vit.state_dict().items() if not torch.equal(w, now[n])}
    early = {
        f"encoder.layer.{i}.attention.{name}.weight"
        for i in (0, 1)
        for name in ("q_proj", "v_proj")
    }
    assert early <= moved
    others = moved - early
    assert others
    assert all(n.startswith(("encoder.layer.2.", "layernorm.")) for n in others)
    for name, weight in study.original.state_dict().items():
        assert torch.equal(weight, vit.state_dict()[name]), name


def test_dinov2_is_still_while_the_new_head_learns(vit):
    study = Study(vit, SETTINGS)
    head = next(study.head.parameters()).detach().clone()
    run(study, SETTINGS.head_steps)
    assert not torch.equal(head, next(study.head.parameters()))
    now = study.result().state_dict()
    assert all(torch.equal(w, now[n]) for n, w in vit.state_dict().items())


def test_the_teacher_gets_no_gradient_and_follows_slowly(vit):
    study = Study(vit, SETTINGS)
    run(study, 12)
    assert all(p.grad is None for p in study.teacher.parameters())
    pairs = zip(study.teacher.parameters(), study.student.parameters(), strict=True)
    start = Study(vit, SETTINGS).student
    far = near = 0.0
    torch.manual_seed(0)
    for (theirs, ours), was in zip(pairs, start.parameters(), strict=True):
        if ours.requires_grad and theirs.shape == vit.layernorm.weight.shape:
            far += float((ours - was).detach().abs().sum())
            near += float((theirs - was).detach().abs().sum())
    assert 0 < near < far / 5


def test_each_cut_is_matched_to_the_other_cut_of_the_same_picture(vit, monkeypatch):
    """Answers swapped wrongly would teach that different pictures are alike."""
    from finetuned_detector import study as module

    calls = []
    monkeypatch.setattr(
        module,
        "mismatch",
        lambda ours, answers: calls.append(answers) or ours.sum() * 0,
    )
    study = Study(vit, SETTINGS)
    marks = torch.eye(32)[:6]  # one answer for each large cut
    monkeypatch.setattr(study.whole, "forward", lambda *_: marks)
    study.losses(*cuts(), 0)
    assert len(calls) == 2 + 2 * 8 + 1
    assert torch.equal(calls[0], marks[3:])
    assert torch.equal(calls[1], marks[:3])
    for k in range(2, 18, 2):
        assert torch.equal(calls[k], marks[:3])
        assert torch.equal(calls[k + 1], marks[3:])


def test_every_second_large_cut_is_partly_hidden():
    torch.manual_seed(0)
    hidden = hide(64, 256, (0.1, 0.5), "cpu").float().mean(1)
    assert (hidden[1::2] == 0).all()
    assert (hidden[::2] >= 0.09).all()
    assert (hidden[::2] <= 0.51).all()
    assert hidden[::2].std() > 0.05


def test_the_running_average_stops_one_answer_winning():
    target = Target(4)
    same = torch.tensor([[5.0, 0, 0, 0]]).repeat(8, 1)
    assert target(same, 0.07)[0, 0] > 0.99
    for _ in range(100):
        answers = target(same, 0.07)
    assert torch.allclose(answers, torch.full((8, 4), 0.25), atol=0.02)


def test_losses_point_the_right_way():
    spread = torch.eye(8)
    assert crowding(spread) < crowding(torch.ones(8, 8) + 0.01 * spread)
    parts = torch.randn(2, 9, 16)
    assert drift(3 * parts, parts) == pytest.approx(0, abs=1e-9)
    assert drift(torch.ones_like(parts), parts) > 0.1
    answers = torch.eye(4)
    assert mismatch(answers, answers) < mismatch(answers.roll(1, 0), answers)
