"""A whole small study run, from pictures to saved weights (#443)."""

import hashlib
import importlib.util
import json
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
import torch
from torchvision.io import write_jpeg
from transformers import Dinov2Config, Dinov2Model

TOOLS = Path(__file__).parents[3] / "tools"


@pytest.fixture
def tool(monkeypatch, tmp_path):
    """The tool with a tiny DINOv2 and four pictures from two sources."""
    monkeypatch.syspath_prepend(str(TOOLS))
    path = TOOLS / "study_dinov2.py"
    spec = importlib.util.spec_from_file_location("study_dinov2", path)
    assert spec
    assert spec.loader
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "study_dinov2", module)
    spec.loader.exec_module(module)
    picture = importlib.import_module("study_pictures").Picture

    pictures = []
    for k in range(4):
        torch.manual_seed(k)
        image = torch.randint(0, 255, (3, 340, 360), dtype=torch.uint8)
        write_jpeg(image, str(tmp_path / f"{k}.jpg"))
        source = "wisard" if k else "sard"
        pictures.append(picture(tmp_path / f"{k}.jpg", source, "", 0.25))
    monkeypatch.setattr(module, "study_pictures", lambda *_, **__: pictures)
    monkeypatch.setattr(module, "commit", lambda: "abc")

    def tiny():
        torch.manual_seed(0)
        shape: dict[str, Any] = {
            "hidden_size": 24,
            "num_attention_heads": 2,
            "num_hidden_layers": 2,
        }
        return Dinov2Model(Dinov2Config(**shape, image_size=224, patch_size=14))

    monkeypatch.setattr(module, "original", tiny)
    return module


def study(tool, monkeypatch, output, *extra):
    words = ["study_dinov2.py", "--camera", "rgb", "--output", str(output)]
    words += ["--wisard", ".", "--public", ".", "--lists", "."]
    words += ["--steps", "4", "--head-steps", "1", "--batch", "2", "--workers", "0"]
    monkeypatch.setattr(sys, "argv", [*words, *extra])
    tool.main()
    return json.loads((output / "study.json").read_text())


def test_a_study_saves_weights_that_load_and_says_what_it_saw(
    tool, monkeypatch, tmp_path
):
    record = study(tool, monkeypatch, tmp_path / "a")
    saved = tmp_path / "a/dinov2/model.safetensors"
    assert record["weights_sha256"] == hashlib.sha256(saved.read_bytes()).hexdigest()
    assert sum(record["drawn"].values()) == 4 * 2
    assert record["pictures"] == {"sard": 1, "wisard": 3}
    loaded: Any = Dinov2Model.from_pretrained(
        tmp_path / "a/dinov2", output_loading_info=True
    )
    _, info = loaded
    assert not info["missing_keys"]
    assert not info["unexpected_keys"]
    steps = [json.loads(x) for x in (tmp_path / "a/log.jsonl").read_text().splitlines()]
    assert [row["step"] for row in steps] == [0, 3]


def test_the_seed_decides_the_result(tool, monkeypatch, tmp_path):
    first = study(tool, monkeypatch, tmp_path / "a", "--seed", "7")
    again = study(tool, monkeypatch, tmp_path / "b", "--seed", "7")
    other = study(tool, monkeypatch, tmp_path / "c", "--seed", "8")
    assert first["weights_sha256"] == again["weights_sha256"]
    assert first["weights_sha256"] != other["weights_sha256"]


def test_an_earlier_run_is_never_written_over(tool, monkeypatch, tmp_path):
    study(tool, monkeypatch, tmp_path / "a")
    with pytest.raises(FileExistsError):
        study(tool, monkeypatch, tmp_path / "a")


def test_a_loss_that_is_not_a_number_stops_the_run(tool, monkeypatch, tmp_path):
    monkeypatch.setattr(tool.Study, "total", lambda *_: torch.tensor(float("nan")))
    with pytest.raises(ValueError, match="step 0"):
        study(tool, monkeypatch, tmp_path / "a")
    assert not (tmp_path / "a/study.json").exists()


def test_the_camera_and_the_shares_reach_the_pictures(tool, monkeypatch, tmp_path):
    chances = {"sard": 0.0, "wisard": 1 / 3}
    given = tool.study_pictures()
    changed = [replace(p, chance=chances[p.source]) for p in given]
    monkeypatch.setattr(tool, "study_pictures", lambda *_, **__: changed)
    cameras = []
    real = tool.Cuts
    monkeypatch.setattr(
        tool,
        "Cuts",
        lambda paths, camera: cameras.append(camera) or real(paths, camera),
    )
    record = study(tool, monkeypatch, tmp_path / "a", "--camera", "thermal")
    assert cameras == ["thermal"]
    assert record["drawn"] == {"wisard": 8}


@pytest.fixture
def scaled(tool, monkeypatch):
    """The loss is scaled up, as in half precision on a GPU; returns the scaler."""
    made = []
    real = torch.amp.GradScaler

    def scaler(device, enabled):
        made.append(real(device, enabled=True))
        return made[-1]

    monkeypatch.setattr(tool.torch.amp, "GradScaler", scaler)
    return made


def test_a_step_with_a_broken_gradient_changes_nothing(
    tool, scaled, monkeypatch, tmp_path
):
    total, follow = tool.Study.total, tool.Study.follow
    weighed, followed = [], []

    def broken_twice(self, losses):
        weighed.append(1)
        value = total(self, losses)
        if len(weighed) in (2, 3):
            weight = self.head.mlp[0].weight
            value = value + torch.sqrt((weight - weight.detach()).abs().sum())
        return value

    def noted(self, step):
        followed.append(step)
        follow(self, step)

    monkeypatch.setattr(tool.Study, "total", broken_twice)
    monkeypatch.setattr(tool.Study, "follow", noted)
    record = study(tool, monkeypatch, tmp_path / "a", "--steps", "6")
    assert followed == [0, 3, 4, 5]
    assert record["skipped_steps"] == 2
    assert scaled[0].get_scale() == 65536 / 4


def test_hidden_parts_are_first_filled_with_the_average_part(
    tool, monkeypatch, tmp_path
):
    fillers = []
    real = tool.Study

    def noted(vit, settings, filler):
        fillers.append(filler)
        return real(vit, settings, filler)

    seen = []
    average = tool.average_part
    monkeypatch.setattr(
        tool, "average_part", lambda *a: seen.append(average(*a)) or seen[-1]
    )
    monkeypatch.setattr(tool, "Study", noted)
    study(tool, monkeypatch, tmp_path / "a")
    assert fillers[0] is seen[0]
    assert fillers[0].abs().sum() > 0


@pytest.mark.usefixtures("scaled")
def test_each_step_starts_from_no_gradient_and_is_clipped(tool, monkeypatch, tmp_path):
    sizes, left, studies = [], [], []
    step, total = torch.optim.AdamW.step, tool.Study.total
    backward = torch.Tensor.backward

    def stepped(self, *args, **given):
        for group in self.param_groups:
            grads = [p.grad.flatten() for p in group["params"] if p.grad is not None]
            sizes.append(float(torch.cat(grads).norm()))
        return step(self, *args, **given)

    def weighed(self, losses):
        studies.append(self)
        return 1e6 * total(self, losses)

    def back(self, *args, **given):
        left.extend(p for p in studies[-1].head.parameters() if p.grad is not None)
        return backward(self, *args, **given)

    monkeypatch.setattr(torch.optim.AdamW, "step", stepped)
    monkeypatch.setattr(tool.Study, "total", weighed)
    monkeypatch.setattr(torch.Tensor, "backward", back)
    study(tool, monkeypatch, tmp_path / "a")
    assert len(sizes) == 2 * 4
    assert sizes == pytest.approx([3] * 8, rel=1e-2)
    assert not left


def test_a_run_whose_steps_are_skipped_stops(tool, monkeypatch, tmp_path):
    def broken(self, large, small, step):
        weight = self.head.mlp[0].weight
        zero = (weight - weight.detach()).abs().sum()
        return {"x": torch.sqrt(zero) * 1.0}  # 0, but its gradient is not a number

    monkeypatch.setattr(tool.Study, "losses", broken)
    monkeypatch.setattr(tool.Study, "total", lambda _, losses: losses["x"])
    monkeypatch.setattr(tool, "MAX_SKIPPED", 2)
    with pytest.raises(ValueError, match="3 steps were skipped"):
        study(tool, monkeypatch, tmp_path / "a")
    monkeypatch.setattr(tool, "MAX_SKIPPED", 20)
    with pytest.raises(ValueError, match="changed nothing"):
        study(tool, monkeypatch, tmp_path / "b")
    assert not (tmp_path / "b/study.json").exists()
