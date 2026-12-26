"""A whole small study run, from pictures to saved weights (#443)."""

import hashlib
import importlib.util
import json
import sys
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
