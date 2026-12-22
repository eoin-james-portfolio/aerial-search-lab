"""A box drawn in the wrong place would mislead every diagnosis (#323)."""

import hashlib
import json

import numpy as np
import pytest
from aerial_search import cli
from aerial_search.evaluation import overlay, predictions
from aerial_search.evaluation.detection import Prediction
from PIL import Image


def ring(image: Image.Image, colour: tuple[int, int, int]) -> tuple[int, ...]:
    """The bounding box (inclusive) of the pixels of one colour."""
    ys, xs = np.nonzero((np.asarray(image) == colour).all(-1))
    return int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())


@pytest.mark.parametrize("scale", [1.0, 4.0])
def test_a_true_box_is_ringed_by_the_pixels_just_outside_it(scale: float) -> None:
    pixels = np.zeros((64, 64), "u1")
    pixels[20:30, 10:16] = 255  # a person filling the box exactly
    out = overlay.draw_boxes(
        Image.fromarray(pixels), np.array([[10, 20, 16, 30]]), scale=scale
    )
    s = int(scale)
    assert ring(out, overlay.TRUE_COLOUR) == (10 * s - 1, 20 * s - 1, 16 * s, 30 * s)
    assert ring(out, (255, 255, 255)) == (10 * s, 20 * s, 16 * s - 1, 30 * s - 1)


def test_predictions_below_the_score_are_left_out() -> None:
    found = Prediction(
        "a", np.array([[10, 20, 16, 30], [40, 40, 50, 50]]), np.array([0.9, 0.2])
    )
    image = Image.new("L", (64, 64))
    out = overlay.draw_boxes(image, np.zeros((0, 4)), found, min_score=0.5)
    left, top, right, _ = ring(out, overlay.PREDICTED_COLOUR)
    assert (left, top) == (8, 18)
    assert right < 39
    assert image.getextrema() == (0, 0)


def test_a_person_crop_near_the_edge_keeps_the_box_on_the_person(tmp_path) -> None:
    pixels = np.zeros((100, 200), "u1")
    pixels[2:12, 4:10] = 255
    Image.fromarray(pixels).save(tmp_path / "a.png")
    box = {"x_center": 7 / 200, "y_center": 0.07, "width": 0.03, "height": 0.1}
    record = {"image": "a.png", "size": [200, 100], "boxes": [box]}
    sheet = overlay.person_sheet([record], tmp_path, count=1, seed=0, min_score=0)
    cell = sheet.crop((0, overlay.CAPTION, *sheet.size))
    x1, y1, x2, y2 = ring(cell, (255, 255, 255))
    assert ring(cell, overlay.TRUE_COLOUR) == (x1 - 1, y1 - 1, x2 + 1, y2 + 1)


def test_an_image_of_another_size_than_its_record_is_refused(tmp_path) -> None:
    Image.new("L", (50, 50)).save(tmp_path / "a.png")
    record = {"image": "a.png", "size": [200, 100], "boxes": []}
    with pytest.raises(ValueError, match="wrong place"):
        overlay.frame_sheet([record], tmp_path, count=1, seed=0, min_score=0)


def test_a_hit_on_a_tiny_person_stays_visible() -> None:
    box = np.array([[30, 30, 32, 32]])
    found = Prediction("a", box, np.array([0.9]))
    out = np.asarray(overlay.draw_boxes(Image.new("L", (64, 64)), box, found))
    assert (out[28, 28:34] == overlay.PREDICTED_COLOUR).all()


def test_the_score_of_a_box_at_the_bottom_right_is_inside_the_image() -> None:
    found = Prediction("a", np.array([[60, 54, 64, 64]]), np.array([0.9]))
    out = overlay.draw_boxes(Image.new("L", (64, 64)), np.zeros((0, 4)), found)
    # Nothing but the score can be left of and above the box's outline.
    assert out.crop((0, 0, 58, 52)).getbbox() is not None


@pytest.fixture
def one_frame(tmp_path):
    """A one-frame test split, and the command line that reads it."""
    fold, name = "210529_Carnation", "210529_Carnation_Enterprise_IR_0024/a.png"
    (tmp_path / "raw" / name).parent.mkdir(parents=True)
    Image.new("L", (64, 48)).save(tmp_path / "raw" / name)
    view = tmp_path / "manifests/folds" / fold / "thermal"
    view.mkdir(parents=True)
    box = {"x_center": 0.5, "y_center": 0.5, "width": 0.25, "height": 0.25}
    record = {"site_day": fold, "image": name, "size": [64, 48], "boxes": [box]}
    (view / "test.jsonl").write_text(json.dumps(record) + "\n")
    flags = ["--output", str(tmp_path / "out.png")]
    flags += ["--manifests", str(tmp_path / "manifests")]
    return name, view / "test.jsonl", [*flags, "--data-root", str(tmp_path / "raw")]


def test_viz_draws_true_boxes_without_a_run(tmp_path, one_frame) -> None:
    fold = ["--fold", "210529_Carnation", "--camera", "thermal"]
    cli.main(["viz", *fold, *one_frame[2]])
    with Image.open(tmp_path / "out.png") as out:
        cell = out.crop((0, overlay.CAPTION, *out.size))
    assert ring(cell, overlay.TRUE_COLOUR) == (23, 17, 40, 30)


def test_viz_draws_a_run_made_on_another_machine(tmp_path, one_frame) -> None:
    name, manifest, flags = one_frame
    recorded = "/elsewhere/folds/210529_Carnation/thermal/test.jsonl"
    digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
    run = tmp_path / "run"
    run.mkdir()
    (run / "run.json").write_text(
        json.dumps({"inputs": [{"path": recorded, "sha256": digest}], "config": {}})
    )
    log = run / predictions.PREDICTIONS_FILENAME
    log.write_text("")
    with pytest.raises(SystemExit, match="1 missing"):
        cli.main(["viz", "--run", str(run), *flags])
    line = {"image": name, "boxes": [[24, 18, 40, 30]], "scores": [0.9]}
    log.write_text(json.dumps(line) + "\n")
    cli.main(["viz", "--run", str(run), *flags])
    with Image.open(tmp_path / "out.png") as out:
        cell = out.crop((0, overlay.CAPTION, *out.size))
    assert ring(cell, overlay.PREDICTED_COLOUR)[:2] == (22, 16)
    with pytest.raises(SystemExit, match="either --run"):
        cli.main(["viz", "--run", str(run), "--fold", "210924_FHL", *flags])
