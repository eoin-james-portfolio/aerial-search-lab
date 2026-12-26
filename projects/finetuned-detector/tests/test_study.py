"""DINOv2 learning from pictures without labels (#443)."""

from dataclasses import replace

import pytest
import torch
from finetuned_detector.study import (
    Head,
    Settings,
    Study,
    Target,
    average_part,
    crowding,
    drift,
    entropy,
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


def test_only_the_planned_weights_move(vit):
    study = build(vit)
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
    study = build(vit)
    head = next(study.head.parameters()).detach().clone()
    run(study, SETTINGS.head_steps)
    assert not torch.equal(head, next(study.head.parameters()))
    now = study.result().state_dict()
    assert all(torch.equal(w, now[n]) for n, w in vit.state_dict().items())


def test_the_teacher_gets_no_gradient_and_follows_slowly(vit):
    study = build(vit)
    run(study, 12)
    assert all(p.grad is None for p in study.teacher.parameters())
    pairs = zip(study.teacher.parameters(), study.student.parameters(), strict=True)
    start = build(vit).student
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
    study = build(vit)
    marks = torch.eye(32)[:6]  # one answer for each large cut
    monkeypatch.setattr(study.whole, "forward", lambda *_: marks)
    study.losses(*cuts(), 0)
    assert len(calls) == 2 + 2 * 8 + 1
    assert torch.equal(calls[0], marks[3:])
    assert torch.equal(calls[1], marks[:3])
    for k in range(2, 18, 2):
        assert torch.equal(calls[k], marks[:3])
        assert torch.equal(calls[k + 1], marks[3:])


def test_one_large_cut_of_each_picture_is_partly_hidden():
    torch.manual_seed(0)
    hidden = hide(64, 256, (0.1, 0.5), "cpu").float().mean(1)
    first, second = hidden[:32], hidden[32:]
    assert ((first > 0) != (second > 0)).all()
    assert (first > 0).sum() == 16
    share = first + second
    assert 0.09 <= share.min() < share.max() <= 0.51
    assert share.std() > 0.05


def test_hidden_parts_start_as_the_average_part_and_are_learned(vit):
    large, _ = cuts()
    parts = vit.embeddings.patch_embeddings(large)
    study = build(vit)
    start = study.student.embeddings.mask_token.detach().clone()
    assert torch.allclose(start[0], parts.mean((0, 1)), atol=1e-6)
    run(study, 12)
    assert not torch.equal(start, study.student.embeddings.mask_token)
    released = vit.embeddings.mask_token
    assert torch.equal(study.result().embeddings.mask_token, released)


def test_only_the_student_is_shown_hidden_parts_and_must_describe_them(
    vit, monkeypatch
):
    from finetuned_detector import study as module

    study = build(vit)
    chosen = torch.zeros(6, 16, dtype=torch.bool)
    chosen[[0, 4, 2], [3, 5, 7]] = True
    monkeypatch.setattr(module, "hide", lambda *_: chosen)
    shown = {}
    for name in ("student", "teacher", "original"):
        model = getattr(study, name)
        real = model.forward

        def noted(*args, name=name, real=real, **given):
            out = real(*args, **given)
            shown.setdefault(name, []).append((given.get("bool_masked_pos"), out))
            return out

        monkeypatch.setattr(model, "forward", noted)
    pairs = []
    real_mismatch = module.mismatch
    monkeypatch.setattr(
        module,
        "mismatch",
        lambda a, b: pairs.append((a, b)) or real_mismatch(a, b),
    )
    drifts = []
    monkeypatch.setattr(
        module, "drift", lambda a, b: drifts.append((a, b)) or drift(a, b)
    )
    losses = study.losses(*cuts(), 0)
    (mask, view), (small_mask, _) = shown["student"]
    assert mask is chosen
    assert small_mask is None
    assert shown["teacher"][0][0] is None
    assert shown["original"][0][0] is None
    guess, answers = pairs[-1]
    at = view.last_hidden_state[:, 1:][chosen]
    assert torch.allclose(guess, study.head(at))
    seen = shown["teacher"][0][1].last_hidden_state[:, 1:][chosen]
    wanted = (study.teacher_head(seen) / 0.04).softmax(-1)
    assert torch.allclose(answers, wanted, atol=1e-5)
    assert float(losses["hidden"].detach()) == pytest.approx(
        float(real_mismatch(guess, answers).detach()) / 2
    )
    # The guard looks at the cuts that hide nothing, against the original.
    ((ours, theirs),) = drifts
    assert torch.equal(ours, view.last_hidden_state[[1, 3, 5], 1:])
    apart = crowding(view.last_hidden_state[:3, 0])
    apart = apart + crowding(view.last_hidden_state[3:, 0])
    assert torch.equal(losses["crowding"], apart)
    original = shown["original"][0][1].last_hidden_state
    assert torch.equal(theirs, original[[1, 3, 5], 1:])


def test_the_total_weighs_the_four_losses_as_planned(vit):
    names = ("cuts", "hidden", "crowding", "drift", "variety", "doubt")
    losses = {n: torch.tensor(10.0**k) for k, n in enumerate(names)}
    settings = replace(SETTINGS, spread=0.1, hold=2.0)
    assert float(build(vit, settings).total(losses)) == pytest.approx(
        1 + 10 + 10 + 2000
    )


def test_the_rates_and_the_teacher_follow_the_schedule(vit):
    study = build(vit, replace(SETTINGS, steps=100, head_steps=10))
    optimiser = torch.optim.AdamW(study.groups())
    vit_group, head = optimiser.param_groups
    assert (vit_group["weight_decay"], head["weight_decay"]) == (0, 0.04)
    seen = {}
    for step in range(100):
        study.set_rates(optimiser, step)
        seen[step] = (vit_group["lr"], head["lr"])
    assert all(seen[k][0] == 0 for k in range(10))
    assert 0 < seen[10][0] < 2e-5
    assert max(v for v, _ in seen.values()) == pytest.approx(1e-4, rel=0.03)
    assert max(h for _, h in seen.values()) == pytest.approx(5e-4, rel=0.03)
    assert seen[99][0] < 1e-6
    assert seen[99][1] < 1e-6

    def moved(step, ours, theirs):
        with torch.no_grad():
            ours.fill_(1)
            theirs.fill_(0)
        study.follow(step)
        return float(theirs.flatten()[0])

    pairs = [
        (study.student.layernorm.weight, study.teacher.layernorm.weight),
        (study.head.mlp[0].bias, study.teacher_head.mlp[0].bias),
    ]
    for ours, theirs in pairs:
        assert moved(0, ours, theirs) == pytest.approx(0.006, rel=1e-3)
        assert moved(50, ours, theirs) == pytest.approx(0.003, rel=1e-3)
        assert moved(99, ours, theirs) < 1e-5


def test_the_log_shows_when_every_picture_gets_the_same_answer():
    same = torch.eye(32)[[0] * 6]
    each = torch.eye(32)[:6]
    assert entropy(same.mean(0, keepdim=True)) - entropy(same) < 1e-4
    assert entropy(each.mean(0, keepdim=True)) - entropy(each) > 1.5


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


def test_the_mismatch_is_the_one_worked_out_by_hand():
    # 0.1 and 0, divided by 0.1, are 1 and 0: shares 0.7311 and 0.2689.
    student, answers = torch.tensor([[0.1, 0.0]]), torch.tensor([[0.25, 0.75]])
    assert float(mismatch(student, answers)) == pytest.approx(1.06326, abs=1e-4)


def test_the_heads_answer_does_not_grow_with_its_features():
    head = Head(8, 32)
    x = torch.randn(5, 8)
    before = head(x)
    with torch.no_grad():
        for weight in list(head.mlp.parameters())[-2:]:
            weight.mul_(1000)
    assert torch.allclose(head(x), before, atol=1e-5)
    assert before.abs().max() <= 1


def test_the_teachers_answers_soften_over_the_first_part_of_the_run(vit, monkeypatch):
    study = build(vit, replace(SETTINGS, steps=100, head_steps=10))
    used = []
    for target in (study.whole, study.parts):
        real = target.forward
        monkeypatch.setattr(
            target, "forward", lambda x, t, real=real: used.append(t) or real(x, t)
        )
    for step in (0, 15, 30, 99):
        study.losses(*cuts(), step)
    assert used == pytest.approx([0.04] * 2 + [0.055] * 2 + [0.07] * 4)
