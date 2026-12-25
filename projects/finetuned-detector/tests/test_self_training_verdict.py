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
# One person per frame, by width in px: one tiny, three small, two larger.
SIZES = (10, 20, 20, 20, 50, 50)
RECORDS = [
    {
        "site_day": FOLD,
        "collection_id": f"{FOLD}_Enterprise_1",
        "camera": CAMERA,
        "image": f"{FOLD}_Enterprise_IR_1/{i}.jpg",
        "size": [200, 200],
        "boxes": [
            {"x_center": 0.5, "y_center": 0.5, "width": w / 200, "height": w / 200}
        ],
    }
    for i, w in enumerate(SIZES)
]


def write_run(
    run_dir: Path, seed: int, manifest: Path, found, steps=600, loose=False, **config
) -> None:
    """A run that finds the people in frames `found`. A `loose` one overlaps
    them by 0.43 (right at IoU 0.25, wrong at 0.5) and its top box is wrong."""
    run_dir.mkdir(parents=True)
    log = PredictionLog(run_dir / "test_predictions.jsonl")
    log.bind(run_dir.name)
    for i, (record, width) in enumerate(zip(RECORDS, SIZES, strict=True)):
        low, shift = 100 - width / 2, 0.4 * width * loose
        box = [low + shift, low, low + shift + width, low + width]
        boxes, scores = [box] * (i in found), [0.9] * (i in found)
        if loose and i == 0:
            boxes, scores = [*boxes, [0, 0, 20, 20]], [*scores, 0.95]
        log.append(Prediction(str(record["image"]), boxes, scores))
    report = evaluate_detections(truths(RECORDS), list(log.done.values()))
    report.write_json(run_dir)
    settings = dict.fromkeys(verdict.SHARED) | {"camera": CAMERA, "fold": FOLD}
    settings["recipe"] = {"steps": steps}
    sha = hashlib.sha256(manifest.read_bytes()).hexdigest()
    inputs = [{"path": str(manifest), "sha256": sha}, {"path": "v", "sha256": "v"}]
    run = {
        **verdict.CLEAN,
        "seed": seed,
        "model_id": run_dir.name,
        "config": settings | config,
        "inputs": inputs,
    }
    (run_dir / "run.json").write_text(json.dumps(run))


def arm(root: Path, name: str, seed: int) -> Path:
    if name == "b":
        return root / f"base/{CAMERA}-{FOLD}-1pct-600steps-seed{seed}"
    return root / f"trial/{CAMERA}-{FOLD}-{name}-seed{seed}"


@pytest.fixture
def judge(tmp_path):
    """Under 32 px, arm B finds the tiny person and one small one (2 of 4) and
    arm C the three small ones (3 of 4). The labeller finds all four."""
    manifest = tmp_path / "test.jsonl"
    manifest.write_text("".join(json.dumps(r) + "\n" for r in RECORDS))
    for seed in verdict.SEEDS:
        labeller = arm(tmp_path, "labeller", seed)
        write_run(labeller, seed, manifest, (0, 1, 2, 3), steps=300)
        (labeller / "unlabelled_predictions.jsonl").write_text(f"boxes {seed}")
        drawn = hashlib.sha256(f"boxes {seed}".encode()).hexdigest()
        write_run(arm(tmp_path, "b", seed), seed, manifest, (0, 1))
        labels = {"predictions_sha256": drawn}
        c = arm(tmp_path, "arm-c", seed)
        write_run(c, seed, manifest, (1, 2, 3), loose=True, labels_from=labels)
    return lambda **kwargs: verdict.judge(
        CAMERA, FOLD, tmp_path / "trial", tmp_path / "base", tmp_path, **kwargs
    )


def test_the_verdict_reads_ap_iou25_and_pooled_recall_against_arm_b(judge):
    # Every other reading of these runs is a loss: ap_iou50, against the
    # labeller, at 0.1 false alarms, unweighted buckets, or the tiny one alone.
    result = judge()
    assert result["verdict"] == "go"
    # COCO's 101 recall levels: C covers 51 at precision 3/4, B 34 at 1.
    assert result["gain_ap_iou25"] == pytest.approx((51 * 0.75 - 34) / 101)
    assert result["change_recall_under_32px"] == pytest.approx(0.25)
    assert result["gain_ap_iou50"] < 0
    assert result["gain_over_labeller_ap_iou25"] < 0


@pytest.mark.parametrize(
    ("gains", "small", "expected"),
    [
        ([0.087, -0.03, -0.03], [0.1, 0.1, 0.1], "stop"),  # one good seed
        ([0.03, 0.02, 0.02], [0.0, 0.0, 0.0], "go"),
        ([0.02, 0.02, 0.02], [0.0, 0.0, 0.0], "go"),  # the line itself passes
        ([0.0199, 0.0199, 0.0199], [0.1, 0.1, 0.1], "stop"),
        ([0.03, 0.02, 0.02], [0.02, -0.02, -0.02], "change"),
        ([0.0, 0.0, 0.0], [-0.1, -0.1, -0.1], "stop"),  # no gain: no second try
    ],
)
def test_the_rule_reads_the_mean_of_three_seeds(gains, small, expected):
    assert verdict.decide(gains, small) == expected


def test_losing_small_people_after_the_change_stops_the_camera(judge, tmp_path):
    lost = [0.03, 0.03, 0.03], [-0.01, 0.0, 0.0]
    assert verdict.decide(*lost) == "change"
    assert verdict.decide(*lost, changed=True) == "stop"
    # Neither trial's runs may pass for the other's.
    with pytest.raises(ValueError, match="arm C must have the change"):
        judge(changed=True)
    for seed in verdict.SEEDS:
        run = arm(tmp_path, "arm-c", seed) / "run.json"
        edit(run, lambda r: r["config"].update(small_unknown=True))
    assert judge(changed=True)["changed"]
    with pytest.raises(ValueError, match="arm C must not have the change"):
        judge()


def test_one_or_two_seeds_give_no_verdict():
    with pytest.raises(ValueError, match="3 seeds"):
        verdict.decide([0.087], [0.03])


def edit(path: Path, change) -> None:
    data = json.loads(path.read_text())
    change(data)
    path.write_text(json.dumps(data))


FAULTS = [
    ("arm-c", lambda r: r.update(status="failed"), "not a clean run"),
    ("arm-c", lambda r: r.update(scratch=True), "not a clean run"),
    ("arm-c", lambda r: r.update(dirty=" M a.py"), "not a clean run"),
    ("b", lambda r: r.update(commit_on_main=False), "not a clean run"),
    ("b", lambda r: r.update(seed=9), "not a clean run"),
    ("b", lambda r: r["config"].update(camera="rgb"), "not a clean run"),
    ("b", lambda r: r["config"].update(fold="other"), "not a clean run"),
    ("b", lambda r: r["config"].update(percent=10), "B differ in .'percent'"),
    ("b", lambda r: r["inputs"][1].update(sha256="x"), "B differ in .'v'"),
    ("b", lambda r: r["config"].update(labels_from={"a": 1}), "only arm C"),
    ("labeller", lambda r: r["config"].update(recipe={"steps": 600}), "'recipe'"),
    ("arm-c", lambda r: r["config"].update(labels_from=None), "did not learn from"),
    (
        "arm-c",
        lambda r: r["config"]["labels_from"].update(predictions_sha256="0"),
        "did not learn from",
    ),
]


@pytest.mark.parametrize(("name", "change", "message"), FAULTS)
def test_a_planted_fault_in_one_run_is_refused(judge, tmp_path, name, change, message):
    edit(arm(tmp_path, name, 8) / "run.json", change)
    with pytest.raises(ValueError, match=message):
        judge()


def test_an_edited_score_is_refused(judge, tmp_path):
    metrics = arm(tmp_path, "arm-c", 8) / "detection_metrics.json"
    edit(metrics, lambda m: m["overall"].update(ap_iou25=0.99))
    with pytest.raises(ValueError, match="re-score differs"):
        judge()


def test_another_runs_predictions_are_refused(judge, tmp_path):
    for name in ("test_predictions.jsonl", "detection_metrics.json"):
        (arm(tmp_path, "arm-c", 8) / name).write_bytes(
            (arm(tmp_path, "labeller", 8) / name).read_bytes()
        )
    with pytest.raises(ValueError, match="not from this run's model"):
        judge()


def test_a_missing_seed_is_an_error(judge, tmp_path):
    run = arm(tmp_path, "arm-c", 9) / "run.json"
    run.rename(run.with_suffix(".gone"))
    with pytest.raises(FileNotFoundError):
        judge()
