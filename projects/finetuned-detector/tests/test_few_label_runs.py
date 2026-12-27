"""Training on the pinned few-label lists (#441)."""

import csv
import hashlib
import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from aerial_search.data import few_labels
from aerial_search.data.records import LeakError
from aerial_search.evaluation import alert_level, predictions
from aerial_search.run import ProvenanceError
from finetuned_detector import cli, dinov2, mark
from finetuned_detector import experiment as be
from finetuned_detector.checkpoints import weights_id
from PIL import Image

BAKER = "220109_Baker_Enterprise_IR_1"
CARNATION = "210529_Carnation_Enterprise_IR_0024"
ERIE = "210417_MtErie_Enterprise_IR_0006"
BOX = {"x_center": 0.4, "y_center": 0.4, "width": 0.25, "height": 0.25}
REAL_BUILD = be.build_model


def record(clip: str, frame: int) -> dict:
    return {
        "site_day": "_".join(clip.split("_")[:2]),
        "collection_id": clip,
        "frame": frame,
        "camera": "thermal",
        "image": f"{clip}/x_{frame}.jpg",
        "size": [64, 48],
        "boxes": [BOX],
    }


ROUND = {
    "train_draw7": [record(ERIE, k) for k in range(3)],
    "train_all": [record(ERIE, k) for k in range(6)],
    "validation_draw7": [record(CARNATION, k) for k in range(2)],
    "test": [record(BAKER, k) for k in range(3)],
}


@pytest.fixture
def lists(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Writes a round that tests on Baker, with its pins; returns the writer."""
    root, raw, pins = tmp_path / "lists", tmp_path / "raw", tmp_path / "pins.tsv"

    def write(files: dict[str, list[dict]]) -> tuple[Path, Path]:
        rows = ["list\tpictures\timages_sha256\tfile_sha256"]
        for name, records in files.items():
            path = root / "thermal/Baker" / f"{name}.jsonl"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("".join(json.dumps(r) + "\n" for r in records))
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            rows.append(f"thermal/Baker/{name}.jsonl\t{len(records)}\t-\t{digest}")
            for r in records:
                image = raw / r["image"]
                image.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(np.full((48, 64, 3), 90, dtype="u1")).save(image)
        pins.write_text("\n".join(rows) + "\n")
        return root, raw

    monkeypatch.setattr(few_labels, "PINS_FILE", pins)

    def untrained(arch: str, **kwargs: Any):  # no download in tests
        kwargs["pretrained"] = False
        return REAL_BUILD(arch, **kwargs)

    monkeypatch.setattr(be, "build_model", untrained)
    return write


def train(
    root: Path, raw: Path, tmp_path: Path, val_frames: int = 100, **changes: Any
) -> dict:
    recipe = be.BaselineRecipe(
        input="native",
        steps=1,
        batch_size=2,
        eval_every=1,
        workers=0,
        warmup_steps=1,
        val_frames=val_frames,
    )
    arguments: dict[str, Any] = {
        "manifests": root,
        "data_root": raw,
        "fold": "Baker",
        "camera": "thermal",
        "seed": 7,
        "recipe": recipe,
        "scratch": True,
        "run_name": "few",
        "device": torch.device("cpu"),
        "repo": tmp_path / "repo",
        "argv": ["x"],
        "labels": "few",
        **changes,
    }
    return be.run_baseline(**arguments)


@pytest.mark.parametrize("labels", ["few", "every", "fewer"])
def test_a_run_trains_tunes_and_is_scored_on_the_pinned_lists(
    labels, lists, tmp_path, monkeypatch
):
    root, raw = lists(ROUND)
    handed: list[Any] = []
    both_levels = alert_level.both_levels

    def noted(tuning, test):
        handed.extend((tuning, test))
        return both_levels(tuning, test)

    monkeypatch.setattr(alert_level, "both_levels", noted)
    summary = train(root, raw, tmp_path, labels=labels)
    directory = Path(summary["run"])
    run = json.loads((directory / "run.json").read_text())
    chosen = "train_all" if labels == "every" else "train_draw7"
    trained = ROUND[chosen][::2] if labels == "fewer" else ROUND[chosen]
    assert labels != "fewer" or len(trained) < len(ROUND[chosen])
    assert run["config"]["labels"] == labels
    assert run["config"]["images"] == {
        "train": len(trained),
        "validation": 2,
        "test": 3,
    }
    assert [Path(i["path"]).name for i in run["inputs"]] == [
        f"{chosen}.jsonl",
        "validation_draw7.jsonl",
        "test.jsonl",
    ]
    # Every clip the run reads is named, for the check against the pinned footage.
    assert run["data"]["directories"] == sorted([BAKER, CARNATION, ERIE])
    tuning = predictions.read_predictions(directory / "validation_predictions.jsonl")
    assert {p.image_id for p in tuning} == {
        r["image"] for r in ROUND["validation_draw7"]
    }
    # The kept weights are those that made the marks.
    weights = torch.load(directory / "weights.pt", weights_only=True)
    made_by = predictions.read_model_id(directory / "validation_predictions.jsonl")
    assert weights_id(weights) == made_by == run["model_id"]
    levels = json.loads((directory / alert_level.FILENAME).read_text())
    assert set(levels) == {"0.1", "1.0"}
    # The level comes from the tuning pictures and the counts from the test pictures.
    for given, chosen in zip(handed, ("validation_draw7", "test"), strict=True):
        images = [r["image"] for r in ROUND[chosen]]
        assert [t.image_id for t in given[0]] == images
        assert {p.image_id for p in given[1]} == set(images)


def test_the_tool_marks_what_the_run_was_scored_on(lists, tmp_path):
    """Same boxes as the test pass: tiles, enlargement and anchors all as trained."""
    root, raw = lists(ROUND)
    recipe = be.BaselineRecipe(
        input="tiled", tile_zoom=2, steps=1, batch_size=2, eval_every=1, workers=0
    )
    run_dir = Path(train(root, raw, tmp_path, recipe=recipe)["run"])
    path = run_dir / alert_level.FILENAME
    levels = json.loads(path.read_text())
    levels["1.0"]["tuning_level"]["level"] = 0.0
    path.write_text(json.dumps(levels))
    mark.mark_clip(raw / BAKER, run_dir, tmp_path / "marked.mp4")
    shown = list(csv.DictReader((tmp_path / "marked.csv").open()))
    scored = [
        (Path(p.image_id).name, *box, score)
        for p in predictions.read_predictions(run_dir / "test_predictions.jsonl")
        for box, score in zip(np.asarray(p.boxes), np.asarray(p.scores), strict=True)
    ]
    assert len(shown) == len(scored) > 0
    sides = ("left", "top", "right", "bottom", "score")
    for row, (name, *numbers) in zip(shown, scored, strict=True):
        assert row["picture"] == name
        assert [float(row[k]) for k in sides] == pytest.approx(numbers, abs=0.051)


def test_a_run_that_would_skip_tuning_pictures_is_refused(lists, tmp_path):
    root, raw = lists(ROUND)
    with pytest.raises(ValueError, match="every tuning picture"):
        train(root, raw, tmp_path, val_frames=1)


def test_a_run_made_on_another_machine_finds_its_test_list(lists, tmp_path):
    root, raw = lists(ROUND)
    directory = Path(train(root, raw, tmp_path)["run"])
    run = json.loads((directory / "run.json").read_text())
    for i in run["inputs"]:
        i["path"] = i["path"].replace(str(root), "/elsewhere")
    assert predictions.run_test_frames(directory, run, root) == ROUND["test"]


def test_an_edited_list_and_a_test_place_in_training_are_refused(lists, tmp_path):
    root, raw = lists(ROUND)
    path = root / "thermal/Baker/train_draw7.jsonl"
    path.write_text(path.read_text().replace("0.4", "0.5"))
    with pytest.raises(ValueError, match="differs from"):
        train(root, raw, tmp_path)
    root, raw = lists({**ROUND, "train_draw7": [record(BAKER, 9)]})
    with pytest.raises(LeakError, match="test place"):
        train(root, raw, tmp_path)
    assert not (tmp_path / "repo").exists()


def test_boxes_from_a_model_other_places_and_a_percent_are_refused(lists, tmp_path):
    root, raw = lists(ROUND)
    refused: tuple[dict[str, Any], ...] = (
        {"labels_from": tmp_path},
        {"label_unlabelled": True},
        {"box_labelled": True},
        {"percent": 10},
        {"labels": None},
        {"fold": "Karen"},
        {"fold": "final"},
        {"fold": "220109_Baker"},
        {"labels": "all"},
    )
    for changes in refused:
        with pytest.raises(ValueError, match=r"boxes from another|give either|round"):
            train(root, raw, tmp_path, **changes)


def test_a_normal_run_checks_the_footage_it_reads(lists, tmp_path, monkeypatch):
    """The fake pictures are not the pinned ones, so a normal run must refuse."""
    root, raw = lists(ROUND)
    state = {"commit": "c", "main_error": None}
    monkeypatch.setattr("aerial_search.run.code_state", lambda **_: state)
    monkeypatch.setattr("aerial_search.run._check_code", lambda *_: (tmp_path, state))
    with pytest.raises(ProvenanceError, match="differs from the pinned list"):
        train(root, raw, tmp_path, scratch=False)


def test_the_smaller_draw_is_every_second_picture_of_the_few_label_draw(lists):
    root, _ = lists(ROUND)
    _, whole = be.few_label_records(root, "thermal", "Baker", 7, "few")
    _, half = be.few_label_records(root, "thermal", "Baker", 7, "fewer")
    assert half["train"] == whole["train"][::2] != whole["train"][:2]
    assert (half["validation"], half["test"]) == (whole["validation"], whole["test"])


def test_the_command_takes_labels_or_a_percent_never_both(capsys):
    parse = cli.build_parser().parse_args
    base = ["train-baseline", "rgb", "--fold", "Baker"]
    assert parse([*base, "--labels", "few"]).percent is None
    assert parse([*base, "--percent", "10"]).labels is None
    for wrong in ([], ["--labels", "few", "--percent", "10"]):
        with pytest.raises(SystemExit):
            parse([*base, *wrong])


# A detector that starts from DINOv2 after it studied unlabelled pictures (#443).
STUDIED = be.BaselineRecipe(
    arch="fasterrcnn_dinov2_small",
    input="native",
    steps=1,
    batch_size=2,
    eval_every=1,
    workers=0,
    warmup_steps=1,
    optimiser="adamw",
    learning_rate=1e-12,  # so that the weights stay what they started as
    backbone_learning_rate=1e-12,
)


@pytest.fixture(scope="module")
def study(tmp_path_factory) -> Path:
    """The folder of a study run of the heat camera, seed 7."""
    folder = tmp_path_factory.mktemp("study")
    torch.manual_seed(3)
    dinov2.Pyramid(pretrained=False).vit.save_pretrained(folder / "dinov2")
    weights = (folder / "dinov2/model.safetensors").read_bytes()
    record = {
        "camera": "thermal",
        "seed": 7,
        "commit": "abc",
        "model": [dinov2.MODEL, dinov2.REVISION],
        "settings": {"steps": 2000},
        "batch": 32,
        "weights_sha256": hashlib.sha256(weights).hexdigest(),
        "pictures": {},
    }
    (folder / "study.json").write_text(json.dumps(record))
    return folder


def test_the_run_starts_from_the_studied_weights_and_says_so(
    study,
    lists,
    tmp_path,
):
    root, raw = lists(ROUND)
    summary = train(root, raw, tmp_path, recipe=STUDIED, studied=study)
    directory = Path(summary["run"])
    weights = torch.load(directory / "weights.pt", weights_only=True)
    torch.manual_seed(3)
    wanted = dinov2.Pyramid(pretrained=False).vit.state_dict()
    for name, weight in wanted.items():
        found = weights[f"backbone.vit.{name}"]
        assert torch.allclose(found, weight, atol=1e-6), name
    config = json.loads((directory / "run.json").read_text())["config"]
    assert config["studied"]["seed"] == 7
    sha = json.loads((study / "study.json").read_text())["weights_sha256"]
    assert config["studied"]["weights_sha256"] == sha


@pytest.mark.parametrize(
    ("camera", "seed", "change", "message"),
    [
        ("rgb", 7, {}, "camera"),
        ("thermal", 8, {}, "seed"),
        ("thermal", 7, {"weights_sha256": "0"}, "weights_sha256"),
        ("thermal", 7, {"model": ["other", "x"]}, "model"),
        ("thermal", 7, {"commit": "abc-dirty"}, "uncommitted"),
    ],
)
def test_another_study_is_refused(study, tmp_path, camera, seed, change, message):
    record = json.loads((study / "study.json").read_text()) | change
    (tmp_path / "study.json").write_text(json.dumps(record))
    (tmp_path / "dinov2").symlink_to(study / "dinov2")
    with pytest.raises(ValueError, match=message):
        dinov2.read_study(tmp_path, camera, seed, scratch=False)


def test_the_small_detector_takes_no_study(study, lists, tmp_path):
    root, raw = lists(ROUND)
    small = replace(STUDIED, arch=be.BaselineRecipe.arch)
    with pytest.raises(ValueError, match="needs a DINOv2 detector"):
        train(root, raw, tmp_path, recipe=small, studied=study)


def test_only_a_scratch_run_may_start_from_uncommitted_code(
    study, lists, tmp_path, monkeypatch
):
    asked = []
    monkeypatch.setattr(dinov2, "read_study", lambda *_, scratch: asked.append(scratch))
    monkeypatch.setattr(be, "build_model", lambda *_, **__: 1 / 0)
    root, raw = lists(ROUND)
    with pytest.raises((ZeroDivisionError, ProvenanceError)):
        train(root, raw, tmp_path, recipe=STUDIED, studied=study)
    with pytest.raises(ProvenanceError):
        train(root, raw, tmp_path, recipe=STUDIED, studied=study, scratch=False)
    assert asked == [True, False]


def test_the_command_hands_the_study_on(monkeypatch):
    seen: dict = {}
    monkeypatch.setattr(be, "run_baseline", lambda **given: seen.update(given) or {})
    words = ["x", "train-baseline", "rgb", "--fold", "Baker", "--labels", "few"]
    cli.main([*words[1:], "--studied", "some/folder"])
    assert seen["studied"] == Path("some/folder")


def test_a_study_fills_every_weight_and_keeps_what_is_frozen(study, tmp_path):
    from safetensors.torch import load_file, save_file

    backbone = dinov2.Pyramid(pretrained=False)
    backbone.load_study(study)
    assert backbone.vit.config._attn_implementation == "eager"
    assert not backbone.vit.embeddings.position_embeddings.requires_grad
    folder = tmp_path / "dinov2"
    folder.mkdir()
    (folder / "config.json").write_text((study / "dinov2/config.json").read_text())
    weights = load_file(study / "dinov2/model.safetensors")
    weights.pop(sorted(weights)[5])
    save_file(weights, folder / "model.safetensors", metadata={"format": "pt"})
    with pytest.raises(ValueError, match="did not fill every weight"):
        backbone.load_study(tmp_path)
