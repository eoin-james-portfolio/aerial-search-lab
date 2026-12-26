"""The tool that marks people in a clip (#441)."""

import csv
import json
from dataclasses import asdict

import av
import numpy as np
import pytest
import torch
from aerial_search.evaluation.detection import Prediction
from finetuned_detector import experiment as be
from finetuned_detector import mark
from PIL import Image


@pytest.fixture
def run_dir(tmp_path):
    recipe = be.BaselineRecipe(input="tiled")
    config = {"camera": "thermal", "recipe": asdict(recipe)}
    folder = tmp_path / "run"
    folder.mkdir()
    (folder / "run.json").write_text(json.dumps({"config": config}))
    levels = {"1.0": {"tuning_level": {"level": 0.5}}}
    levels["0.1"] = {"tuning_level": {"level": None}}
    (folder / "alert_level_scores.json").write_text(json.dumps(levels))
    model = be.build_model(recipe.arch, pretrained=False)
    torch.save(model.state_dict(), folder / "weights.pt")
    return folder


@pytest.fixture
def clip(tmp_path):
    """Names that sort wrongly as text: 2 comes before 10."""
    folder = tmp_path / "clip"
    folder.mkdir()
    for number in (2, 10, 100):
        Image.new("RGB", (161, 121), (number, 0, 0)).save(folder / f"x_{number}.png")
    return folder


def test_only_marks_at_the_alert_level_are_kept(run_dir, clip, tmp_path, monkeypatch):
    def found(model, frames, device, **kwargs):
        for record in frames.records:
            boxes = np.array([[10, 10, 40, 60], [80, 20, 99, 50]], dtype=float)
            yield Prediction(record["image"], boxes, np.array([0.5, 0.49]))

    monkeypatch.setattr(be, "iter_predictions", found)
    out = tmp_path / "out/marked.mp4"
    summary = mark.mark_clip(clip, run_dir, out)
    assert (summary["pictures"], summary["marks"]) == (3, 3)
    rows = list(csv.DictReader(out.with_suffix(".csv").open()))
    assert [r["picture"] for r in rows] == ["x_2.png", "x_10.png", "x_100.png"]
    assert rows[1]["seconds"] == "0.2"
    assert [rows[0][k] for k in ("left", "top", "right", "bottom")] == [
        "10",
        "10",
        "40",
        "60",
    ]
    with av.open(str(out)) as video:
        shown = [f.to_ndarray(format="rgb24") for f in video.decode(video=0)]
    assert len(shown) == 3
    assert shown[0].shape == (120, 160, 3)
    assert shown[0][5:8, 15:35, 0].max() > 150  # the box drawn above the person
    assert shown[0][14:16, 85:95, 0].max() < 100  # and none for the weaker mark


def test_the_saved_detector_runs_on_a_video(run_dir, tmp_path):
    source = tmp_path / "flight.mp4"
    with av.open(str(source), "w") as video:
        stream = video.add_stream("libx264", rate=30)
        size = stream.cctx
        size.width, size.height, size.pix_fmt = 160, 128, "yuv420p"
        for _ in range(30):
            frame = av.VideoFrame.from_ndarray(np.zeros((128, 160, 3), dtype="u1"))
            video.mux(stream.encode(frame))
        video.mux(stream.encode())
    summary = mark.mark_clip(source, run_dir, tmp_path / "marked.mp4")
    assert summary["pictures"] == 5  # one second, read at 5 pictures a second


def test_a_run_without_an_alert_level_or_an_empty_folder_is_refused(run_dir, tmp_path):
    with pytest.raises(ValueError, match="no alert level"):
        mark.load_run(run_dir, "0.1")
    (tmp_path / "empty").mkdir()
    with pytest.raises(ValueError, match="no pictures"):
        mark.mark_clip(tmp_path / "empty", run_dir, tmp_path / "x.mp4")
