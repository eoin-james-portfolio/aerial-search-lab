"""The tool that marks people in a clip (#441)."""

import csv
import json
from dataclasses import asdict
from fractions import Fraction

import av
import numpy as np
import pytest
import torch
from aerial_search.evaluation.detection import Prediction
from finetuned_detector import cli, mark
from finetuned_detector import experiment as be
from PIL import Image

DINOV2 = "fasterrcnn_dinov2_small"


@pytest.fixture
def run_dir(tmp_path, request):
    arch = getattr(request, "param", be.BaselineRecipe.arch)
    recipe = be.BaselineRecipe(arch=arch, input="tiled")
    config = {"camera": "thermal", "recipe": asdict(recipe)}
    folder = tmp_path / "run"
    folder.mkdir()
    (folder / "run.json").write_text(json.dumps({"config": config}))
    levels = {"1.0": {"tuning_level": {"level": 0.5}}}
    levels["0.1"] = {"tuning_level": {"level": None}}
    (folder / "alert_level_scores.json").write_text(json.dumps(levels))
    sizes = be.ANCHORS.get(arch, ())
    model = be.build_model(arch, pretrained=False, anchor_sizes=sizes)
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
    assert rows[1]["seconds"] == "0.20"
    assert [rows[0][k] for k in ("left", "top", "right", "bottom")] == [
        "10.0",
        "10.0",
        "40.0",
        "60.0",
    ]
    with av.open(str(out)) as video:
        shown = [f.to_ndarray(format="rgb24") for f in video.decode(video=0)]
    assert len(shown) == 3
    assert shown[0].shape == (120, 160, 3)
    assert shown[0][5:8, 15:35, 0].max() > 150  # the box drawn above the person
    assert shown[0][14:16, 85:95, 0].max() < 100  # and none for the weaker mark


def video_of(path, times: list[float]) -> None:
    """A small video with a frame at each of `times`, in seconds."""
    with av.open(str(path), "w") as video:
        stream = video.add_stream("libx264", rate=30)
        size = stream.codec_context
        size.width, size.height, size.pix_fmt = 160, 128, "yuv420p"
        size.time_base = Fraction(1, 1000)
        for seconds in times:
            frame = av.VideoFrame.from_ndarray(np.zeros((128, 160, 3), dtype="u1"))
            frame.pts, frame.time_base = round(seconds * 1000), Fraction(1, 1000)
            video.mux(stream.encode(frame))
        video.mux(stream.encode())


@pytest.mark.parametrize(
    ("times", "read"),
    [
        ([k / 30 for k in range(30)], [0, 0.2, 0.4, 0.6, 0.8]),
        ([10 + k / 30 for k in range(30)], [0, 0.2, 0.4, 0.6, 0.8]),  # starts late
        ([k / 2 for k in range(4)], [0, 0.5, 1, 1.5]),  # slower than 5 a second
        ([0, 0.1, 0.2, 5, 5.1, 5.2, 5.3], [0, 0.2, 5, 5.2]),  # a gap
    ],
)
def test_a_video_is_read_at_five_pictures_a_second_and_keeps_its_times(
    times, read, run_dir, tmp_path
):
    source, scratch = tmp_path / "flight.mkv", tmp_path / "scratch"
    video_of(source, times)
    scratch.mkdir()
    seen = [seconds for _, seconds, _ in mark.pictures(source, scratch)]
    assert seen == pytest.approx(read, abs=0.002)
    summary = mark.mark_clip(source, run_dir, tmp_path / "marked.mp4")
    assert summary["pictures"] == len(read)
    with av.open(str(tmp_path / "marked.mp4")) as video:
        shown = [float(f.time or 0) for f in video.decode(video=0)]
    assert shown == pytest.approx(read, abs=0.002)


def test_a_run_without_an_alert_level_or_an_empty_folder_is_refused(run_dir, tmp_path):
    with pytest.raises(ValueError, match="no alert level"):
        mark.load_run(run_dir, "0.1")
    (tmp_path / "empty").mkdir()
    with pytest.raises(ValueError, match="no pictures"):
        mark.mark_clip(tmp_path / "empty", run_dir, tmp_path / "x.mp4")


def test_the_original_is_never_replaced(run_dir, tmp_path):
    source = tmp_path / "flight.mp4"
    video_of(source, [0, 0.2])
    before = source.read_bytes()
    with pytest.raises(ValueError, match="replace the original"):
        mark.mark_clip(source, run_dir, source)
    assert source.read_bytes() == before


@pytest.mark.parametrize("run_dir", [be.BaselineRecipe.arch, DINOV2], indirect=True)
def test_the_faster_way_gives_the_same_boxes(run_dir):
    """The faster attention changes no box."""
    config = json.loads((run_dir / "run.json").read_text())["config"]["recipe"]
    fast, _, _ = mark.load_run(run_dir, "1.0")
    slow = be.build_model(
        config["arch"],
        pretrained=False,
        anchor_sizes=be.ANCHORS.get(config["arch"], ()),
        score_floor=config["score_floor"],
        top_k=config["top_k"],
    )
    slow.load_state_dict(torch.load(run_dir / "weights.pt", weights_only=True))
    if config["arch"] == DINOV2:
        assert fast.backbone.vit.config._attn_implementation == "sdpa"
        assert slow.backbone.vit.config._attn_implementation == "eager"
    picture = torch.rand(3, 112, 168, generator=torch.Generator().manual_seed(0))
    with torch.no_grad():
        (new,), (old,) = fast.eval()([picture]), slow.eval()([picture])
    assert len(old["boxes"])
    torch.testing.assert_close(new["boxes"], old["boxes"], atol=0.01, rtol=0)
    torch.testing.assert_close(new["scores"], old["scores"], atol=1e-4, rtol=0)


@pytest.mark.parametrize(("asked", "used"), [([], "mps"), (["--device", "cpu"], "cpu")])
def test_the_graphics_chip_is_used_unless_another_is_asked_for(
    asked, used, monkeypatch, tmp_path
):
    devices = []
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    monkeypatch.setattr(
        mark, "mark_clip", lambda *_, device, **__: devices.append(device) or {}
    )
    cli.main(["mark", str(tmp_path / "clip"), "--run", str(tmp_path), *asked])
    assert devices == [used]
