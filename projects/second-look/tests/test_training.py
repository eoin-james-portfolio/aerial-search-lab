"""Crops matched to the wrong boxes, or a wrong choice, would spoil a result."""

from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from aerial_search.evaluation.detection import Prediction
from PIL import Image
from second_look import crops, training
from second_look.model import SecondLook
from second_look.recipe import Recipe


class Brightness(torch.nn.Module):
    def forward(self, pixels):
        return pixels.float().mean(dim=(1, 2, 3))


def test_every_logit_belongs_to_its_own_box(tmp_path, monkeypatch):
    # Each box covers a square of its own grey level; frames hold 3, 0, 2, 1.
    monkeypatch.setattr(training, "AT_ONCE", 4)
    levels = [[10, 60, 200], [], [90, 30], [150]]
    records, boxes = [], []
    for n, greys in enumerate(levels):
        image = np.zeros((48, 64, 3), dtype="u1")
        for k, grey in enumerate(greys):
            image[:, 20 * k : 20 * k + 20] = grey
        Image.fromarray(image).save(tmp_path / f"{n}.png")
        records.append({"image": f"{n}.png", "size": [64, 48]})
        corners = [[20 * k + 5, 20, 20 * k + 15, 30] for k in range(len(greys))]
        boxes.append(np.array(corners, dtype=float).reshape(-1, 4))
    for workers in (0, 2):
        cut = crops.frame_crops(records, boxes, tmp_path, 2, workers)
        model: Any = Brightness()
        logits, _ = training.look(model, cut, torch.device("cpu"))
        assert [z.tolist() for z in logits] == levels


def test_the_choice_reads_recall_then_ap_then_the_earlier_step():
    def row(step, weight, recall, ap):
        return {"step": step, "weight": weight, "recall_at_0.1": recall, "ap_iou25": ap}

    low, first = row(1, 0.0, 0.2, 0.9), row(2, 0.5, 0.3, 0.5)
    rows = [row(3, 0.25, 0.3, 0.5), low, row(2, 0.75, 0.3, 0.5), first]
    assert training.best_row(rows) is first
    better = row(4, 1.0, 0.3, 0.6)
    assert training.best_row([*rows, better]) is better


def test_the_mix_is_a_geometric_mean_and_none_of_it_is_the_detector():
    p = Prediction("a", [[0, 0, 1, 1], [2, 2, 3, 3]], [0.9, 0.4])
    logits = np.array([0.0, 100.0], dtype=np.float32)
    assert training.mix(p, logits, 0) is p
    half = np.asarray(training.mix(p, logits, 0.5).scores)
    np.testing.assert_allclose(half, np.sqrt([0.45, 0.4]))
    whole = np.asarray(training.mix(p, logits, 1).scores)
    np.testing.assert_allclose(whole, np.array([0.5, 1.0]))


def test_the_test_frames_cannot_be_passed_to_the_training(tiny_tower):
    split: dict = {"train": [], "validation": [], "test": []}
    model = SecondLook(tiny_tower(Recipe()), "frozen", Recipe())
    cpu = torch.device("cpu")
    with pytest.raises(ValueError, match="only training and validation"):
        training.fit(model, split, split, Path(), Recipe(), 7, cpu, 0)


def test_every_training_crop_has_its_own_label(tmp_path, monkeypatch, record):
    # People are white on black, so a crop's centre tells what it shows.
    records, boxes = [], []
    for k, corner in enumerate([(4, 4), (30, 10), (44, 24)]):
        records.append(record("210417_MtErie", f"t{k}", corner))
        image = np.zeros((48, 64, 3), dtype="u1")
        x, y = corner
        image[y : y + 16, x : x + 12] = 255
        path = tmp_path / records[-1]["image"]
        path.parent.mkdir(exist_ok=True)
        Image.fromarray(image).save(path, quality=100)
        wrong = [[1.0, 32, 13, 47]] * k
        boxes.append(Prediction(records[-1]["image"], wrong, [0.5] * k))
    seen = {}
    monkeypatch.setattr(
        training, "train", lambda _, c, labels, *__: seen.update(c=c, k=labels) or {}
    )
    split = {"train": records, "validation": records[:1]}
    found = {"train": boxes, "validation": boxes[:1]}
    model: Any = None
    cpu = torch.device("cpu")
    training.fit(model, split, found, tmp_path, Recipe(), 7, cpu, 0)
    centres = [c[0, c.shape[1] // 2, c.shape[2] // 2] > 128 for c in seen["c"]]
    assert centres == (seen["k"] == crops.PERSON).tolist()
    assert (seen["k"] == crops.PERSON).sum() == 12
    assert (seen["k"] == crops.NOT_PERSON).sum() == 3 + 3


def test_training_moves_people_up_and_puts_the_best_step_back(tiny_tower):
    recipe = replace(Recipe(), batch_size=8, steps=20, eval_every=10, warmup_steps=1)
    recipe = replace(recipe, head_lr=0.1)
    model = SecondLook(tiny_tower(), "lora", recipe)
    cut = [np.full((3, 8, 8), grey, dtype="u1") for grey in [250] * 4 + [5] * 4]
    labels = np.array([crops.PERSON] * 4 + [crops.NOT_PERSON] * 4)
    states = {}

    def validate(step):  # step 10 is better than step 20
        states[step] = model.trained()
        row = {"step": step, "weight": 0.5, "ap_iou25": 0.0}
        return [{**row, "recall_at_0.1": 1 / step}]

    cpu = torch.device("cpu")
    history = training.train(model, cut, labels, validate, recipe, 7, cpu)
    assert history["best_step"] == 10
    after = model.trained()
    assert all(torch.equal(after[name], states[10][name]) for name in after)
    assert not any(torch.equal(after[name], states[20][name]) for name in after)
    assert all(after[name].any() for name in after if name.endswith("up"))
    (bright,), (dark,) = (
        training.look(model, [[c]], cpu)[0] for c in (cut[0], cut[-1])
    )
    assert bright > 0 > dark
