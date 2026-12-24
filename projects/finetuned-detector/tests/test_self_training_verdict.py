"""The go-or-stop rule of milestone 05's trial, and the runs it must refuse."""

import hashlib
import importlib.util
import json
from pathlib import Path

import pytest
from aerial_search.evaluation.detection import Prediction, evaluate_detections
from aerial_search.evaluation.predictions import PredictionLog, truths

TOOL = Path(__file__).resolve().parents[3] / "tools" / "self_training_verdict.py"
spec = importlib.util.spec_from_file_location("self_training_verdict", TOOL)
assert spec
assert spec.loader
verdict = importlib.util.module_from_spec(spec)
spec.loader.exec_module(verdict)

CAMERA, FOLD = "thermal", "210417_MtErie"
BOX = [10.0, 10.0, 20.0, 20.0]  # the person drawn by RECORDS, 10 px across
RECORDS = [
    {
        "site_day": FOLD,
        "collection_id": f"{FOLD}_Enterprise_1",
        "camera": CAMERA,
        "image": f"{FOLD}_Enterprise_IR_1/{i}.jpg",
        "size": [100, 100],
        "boxes": [{"x_center": 0.15, "y_center": 0.15, "width": 0.1, "height": 0.1}],
    }
    for i in range(4)
]


def write_run(run_dir: Path, seed: int, found: int, manifest: Path, **config) -> None:
    """A run whose predictions find the person in the first `found` frames."""
    run_dir.mkdir(parents=True)
    predictions = [
        Prediction(str(r["image"]), [BOX] * (i < found), [0.9] * (i < found))
        for i, r in enumerate(RECORDS)
    ]
    log = PredictionLog(run_dir / "test_predictions.jsonl")
    log.bind("model")
    for p in predictions:
        log.append(p)
    evaluate_detections(truths(RECORDS), predictions).write_json(run_dir)
    sha = hashlib.sha256(manifest.read_bytes()).hexdigest()
    settings = dict.fromkeys(verdict.SHARED) | {"camera": CAMERA, "fold": FOLD}
    run = {
        **verdict.CLEAN,
        "seed": seed,
        "config": settings | config,
        "inputs": [{"path": str(manifest), "sha256": sha}],
    }
    (run_dir / "run.json").write_text(json.dumps(run))


@pytest.fixture
def judge(tmp_path):
    """Arm B finds 2 of 4 people and arm C 3 of 4, in each seed."""
    manifest = tmp_path / "test.jsonl"
    manifest.write_text("".join(json.dumps(r) + "\n" for r in RECORDS))
    for seed in verdict.SEEDS:
        labeller = tmp_path / f"trial/{CAMERA}-{FOLD}-labeller-seed{seed}"
        write_run(labeller, seed, 1, manifest)
        (labeller / "unlabelled_predictions.jsonl").write_text(f"boxes {seed}")
        drawn = hashlib.sha256(f"boxes {seed}".encode()).hexdigest()
        b = tmp_path / f"base/{CAMERA}-{FOLD}-1pct-600steps-seed{seed}"
        write_run(b, seed, 2, manifest)
        c = tmp_path / f"trial/{CAMERA}-{FOLD}-arm-c-seed{seed}"
        write_run(c, seed, 3, manifest, labels_from={"predictions_sha256": drawn})
    return lambda: verdict.judge(
        CAMERA, FOLD, tmp_path / "trial", tmp_path / "base", tmp_path
    )


def test_a_gain_that_keeps_small_people_is_a_go(judge):
    result = judge()
    assert result["verdict"] == "go"
    assert result["change_recall_under_32px"] == pytest.approx(0.25)
    assert result["gain_ap_iou25"] > 0.2


@pytest.mark.parametrize(
    ("gains", "small", "expected"),
    [
        ([0.087, -0.03, -0.03], [0.1, 0.1, 0.1], "stop"),  # one good seed
        ([0.03, 0.02, 0.02], [0.0, 0.0, 0.0], "go"),
        ([0.03, 0.02, 0.02], [0.02, -0.02, -0.02], "change"),
        ([0.0, 0.0, 0.0], [-0.1, -0.1, -0.1], "stop"),  # no gain: no second try
    ],
)
def test_the_rule_reads_the_mean_of_three_seeds(gains, small, expected):
    assert verdict.decide(gains, small) == expected


def test_one_or_two_seeds_give_no_verdict():
    with pytest.raises(ValueError, match="3 seeds"):
        verdict.decide([0.087], [0.03])


def edit(path: Path, change) -> None:
    data = json.loads(path.read_text())
    change(data)
    path.write_text(json.dumps(data))


@pytest.mark.parametrize(
    ("file", "change", "message"),
    [
        (
            "detection_metrics.json",
            lambda d: d["overall"].update(ap_iou25=0.99),
            "re-score differs",
        ),
        ("run.json", lambda d: d.update(dirty=" M a.py"), "not a clean run"),
        ("run.json", lambda d: d.update(seed=9), "not a clean run"),
        (
            "run.json",
            lambda d: d["config"].update(recipe={"steps": 1200}),
            r"differ in \['recipe'\]",
        ),
        (
            "run.json",
            lambda d: d["config"]["labels_from"].update(predictions_sha256="0"),
            "did not learn from",
        ),
    ],
)
def test_a_planted_fault_in_one_run_is_refused(judge, tmp_path, file, change, message):
    edit(tmp_path / f"trial/{CAMERA}-{FOLD}-arm-c-seed8" / file, change)
    with pytest.raises(ValueError, match=message):
        judge()


def test_a_missing_seed_is_an_error(judge, tmp_path):
    run = tmp_path / f"trial/{CAMERA}-{FOLD}-arm-c-seed9/run.json"
    run.rename(run.with_suffix(".gone"))
    with pytest.raises(FileNotFoundError):
        judge()
