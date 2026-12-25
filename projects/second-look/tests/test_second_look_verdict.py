"""The go-or-stop rule of milestone 06's trial, and the runs it must refuse."""

import hashlib
import importlib.util
import json
from pathlib import Path

import pytest
from aerial_search.evaluation.detection import Prediction, evaluate_detections
from aerial_search.evaluation.predictions import PredictionLog, truths
from second_look import repeated

TOOL = Path(__file__).resolve().parents[3] / "tools" / "second_look_verdict.py"
spec = importlib.util.spec_from_file_location("second_look_verdict", TOOL)
assert spec
assert spec.loader
verdict = importlib.util.module_from_spec(spec)
spec.loader.exec_module(verdict)

CAMERA = "thermal"
PERSON, FRAMES = [90.0, 90, 110, 110], 20  # so two false alarms are within 0.1


def record(fold: str, frame: int, clip: str = "1") -> dict:
    box = {"x_center": 0.5, "y_center": 0.5, "width": 0.1, "height": 0.1}
    return {
        "site_day": fold,
        "collection_id": f"{fold}_Enterprise_{clip}",
        "frame": frame,
        "camera": CAMERA,
        "image": f"{fold}_Enterprise_IR_{clip}/{frame}.jpg",
        "size": [200, 200],
        "boxes": [box],
    }


def write_run(run_dir: Path, inputs, records, wrong, scores, seed, config) -> None:
    """Every frame finds its person at `scores[0]`; frame i has the wrong box
    `wrong[i]` at `scores[1]`."""
    run_dir.mkdir(parents=True)
    log = PredictionLog(run_dir / "test_predictions.jsonl")
    log.bind(run_dir.name)
    for i, r in enumerate(records):
        found = [(scores[0], PERSON)] + [(scores[1], b) for b in wrong.get(i, [])]
        found.sort(key=lambda x: -x[0])
        # Best score first in arm 0, whose order the arms keep.
        if "arm" in config:
            found.sort(key=lambda x: x[1] == PERSON)
        log.append(Prediction(r["image"], [b for _, b in found], [s for s, _ in found]))
    report = evaluate_detections(truths(records), list(log.done.values()))
    report.write_json(run_dir)
    run = {
        **verdict.CLEAN,
        "commit": "c",
        "seed": seed,
        "model_id": run_dir.name,
        "config": config,
        "inputs": inputs,
    }
    (run_dir / "run.json").write_text(json.dumps(run))


@pytest.fixture
def trial(tmp_path):
    """Builds the trial. In arm 0 wrong boxes outrank people (0.9 and 0.5); in
    `lora` people come first; `frozen` changes nothing."""

    def build(wrong: dict[int, list]) -> Path:
        for fold in verdict.FOLDS:
            records = [record(fold, k) for k in range(FRAMES)]
            manifest = tmp_path / fold / "test.jsonl"
            manifest.parent.mkdir()
            manifest.write_text("".join(json.dumps(r) + "\n" for r in records))
            sha = hashlib.sha256(manifest.read_bytes()).hexdigest()
            inputs = [{"path": str(manifest), "sha256": sha}]
            for seed in verdict.SEEDS:
                base = tmp_path / "trial" / f"{CAMERA}-{fold}"
                detector = Path(f"{base}-detector-seed{seed}")
                config = {**verdict.BASELINE, "camera": CAMERA, "fold": fold}
                config |= {"recipe": {"steps": 600}, "tiling": None}
                write_run(detector, inputs, records, wrong, (0.5, 0.9), seed, config)
                source = {"model_id": detector.name, "config": config}
                for name in verdict.ARMS:
                    arm = Path(f"{base}-{name}-seed{seed}")
                    mine = {"camera": CAMERA, "fold": fold, "arm": name}
                    mine |= {"recipe": {"merge_iou": 0.1}, "detector": source}
                    scores = (0.8, 0.1) if name == "lora" else (0.5, 0.9)
                    write_run(arm, inputs, records, wrong, scores, seed, mine)
        return tmp_path / "trial"

    return build


def judge(trial: Path) -> dict:
    return verdict.judge(CAMERA, trial, trial.parent)


SCATTERED = {k: [[10.0 * (k // 2), 0, 10.0 * (k // 2) + 9, 9]] for k in range(0, 20, 2)}
ONE_OBJECT = {k: [[10.0, 10, 30, 30]] for k in range(5, 12)}


def test_many_different_wrong_objects_rejected_is_a_go(trial):
    result = judge(trial(SCATTERED))
    assert result["verdict"] == "go"
    assert result["mean_change"]["lora"]["recall_at_0.1"] == 1
    assert result["mean_change"]["lora"]["recall_at_0.1_without_objects"] == 1
    # At 1 false alarm per image arm 0 finds everyone too.
    assert result["mean_change"]["lora"]["recall_under_32px"] == 0


def test_one_repeated_object_rejected_is_not_a_go(trial, monkeypatch):
    # A budget that lets the whole object through as confident false alarms.
    monkeypatch.setattr(repeated, "BUDGET", 0.5)
    result = judge(trial(ONE_OBJECT))
    assert result["mean_change"]["lora"]["recall_at_0.1"] == 1
    assert result["mean_change"]["lora"]["recall_at_0.1_without_objects"] == 0
    assert result["verdict"] == "unclear"
    assert result["most_repeated_wrong_objects"][verdict.FOLDS[0]][0]["frames"] == 7


def test_a_missing_run_gives_no_verdict(trial):
    root = trial(SCATTERED)
    run = root / f"{CAMERA}-{verdict.FOLDS[1]}-lora-seed9/run.json"
    run.rename(run.with_suffix(".gone"))
    with pytest.raises(FileNotFoundError):
        judge(root)


FAULTS = [
    ("lora", lambda r: r.update(status="failed"), "not a clean run"),
    ("lora", lambda r: r.update(scratch=True), "not a clean run"),
    ("detector", lambda r: r.update(dirty=" M a"), "not a clean run"),
    ("frozen", lambda r: r.update(commit_on_main=False), "not a clean run"),
    ("lora", lambda r: r.update(seed=9), "not a clean run"),
    ("lora", lambda r: r["config"].update(fold="other"), "not a clean run"),
    ("lora", lambda r: r.update(model_id="x"), "not from this run's model"),
    ("lora", lambda r: r["config"].update(arm="frozen"), "not of this detector run"),
    ("lora", lambda r: r["config"]["detector"].update(model_id="x"), "not of this"),
    ("lora", lambda r: r.update(commit="x"), "different commits"),
    ("detector", lambda r: r["config"].update(percent=1), "not the baseline"),
    ("detector", lambda r: r["config"]["recipe"].update(steps=300), "not the baseline"),
    ("lora", lambda r: r["config"]["recipe"].update(lora_rank=4), "share their"),
]


@pytest.mark.parametrize(("name", "change", "message"), FAULTS)
def test_a_planted_fault_in_one_run_is_refused(trial, name, change, message):
    root = trial(SCATTERED)
    path = root / f"{CAMERA}-{verdict.FOLDS[0]}-{name}-seed8/run.json"
    run = json.loads(path.read_text())
    change(run)
    path.write_text(json.dumps(run))
    with pytest.raises(ValueError, match=message):
        judge(root)


def test_other_boxes_or_an_edited_score_are_refused(trial):
    root = trial(SCATTERED)
    lora = root / f"{CAMERA}-{verdict.FOLDS[0]}-lora-seed8"
    path = lora / "detection_metrics.json"
    saved = path.read_text()
    edited = json.loads(saved)
    edited["overall"]["ap_iou25"] = 0.99
    path.write_text(json.dumps(edited))
    with pytest.raises(ValueError, match="re-score differs"):
        judge(root)
    path.write_text(saved)
    # The same scores on a wrong box moved by one pixel.
    path = lora / "test_predictions.jsonl"
    path.write_text(
        path.read_text().replace("[0.0, 0.0, 9.0, 9.0]", "[1.0, 0.0, 9.0, 9.0]")
    )
    with pytest.raises(ValueError, match="other boxes"):
        judge(root)
