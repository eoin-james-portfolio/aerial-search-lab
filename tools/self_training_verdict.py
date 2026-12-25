"""Go or stop for one camera of the self-training trial (milestone 05, step 3).

    uv run python tools/self_training_verdict.py thermal 210417_MtErie
    uv run python tools/self_training_verdict.py rgb 210924_FHL --changed

Arm C (labels plus self-made labels) against arm B (labels only), seeds 7, 8
and 9. Every run is checked and re-scored from its predictions first. The rule
is the milestone's Kill section: `stop`, `go`, or `change` (the gain holds but
small people are lost, so one change is allowed). A missing seed is an error.
`--changed` reads the trial of that one change (`--small-unknown`), where losing
small people is a `stop`.
"""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean

from aerial_search.evaluation.predictions import (
    read_model_id,
    run_test_frames,
    score_file,
)

SEEDS = (7, 8, 9)
MIN_GAIN = 0.02  # mean ap_iou25, C minus B
LABELLER_STEPS = 300
SMALL = ("very_tiny", "tiny", "small")  # the scorer's buckets under 32 px
FPPI = "1.0"  # false alarms per image at which small-person recall is read
CLEAN = {"status": "completed", "scratch": False, "dirty": "", "commit_on_main": True}
SHARED = (
    "method",
    "camera",
    "fold",
    "percent",
    "recipe",
    "tiling",
    "weights",
    "limit_frames",
)


def small_recall(metrics: dict) -> float:
    """Recall of people under 32 px: those found in each size bucket, over all.

    The scorer matches each bucket on its own, so this can differ slightly from
    one bucket of 0 to 32 px."""
    buckets = [metrics["by_size"][name] for name in SMALL]
    buckets = [b for b in buckets if b["n_ground_truth"]]
    people = sum(b["n_ground_truth"] for b in buckets)
    if not people:
        raise ValueError("no person under 32 px, so the harm line cannot be read")
    found = sum(round(b["recall_at_fppi"][FPPI] * b["n_ground_truth"]) for b in buckets)
    return found / people


def load(run_dir: Path, camera: str, fold: str, seed: int, manifests: Path) -> dict:
    """A run's record and metrics, refused unless clean and equal to a re-score."""
    run = json.loads((run_dir / "run.json").read_text())
    config = run["config"]
    wanted = {**CLEAN, "seed": seed}
    wrong = [key for key, value in wanted.items() if run.get(key) != value]
    if wrong or (config["camera"], config["fold"]) != (camera, fold):
        raise ValueError(f"{run_dir} is not a clean run of this trial: {wrong}")
    saved = json.loads((run_dir / "detection_metrics.json").read_text())
    predictions = run_dir / "test_predictions.jsonl"
    if read_model_id(predictions) != run["model_id"]:
        raise ValueError(f"{predictions} is not from this run's model")
    report = score_file(predictions, run_test_frames(run_dir, run, manifests))
    if json.loads(json.dumps(report.to_dict())) != saved:
        raise ValueError(f"{run_dir}: the re-score differs from the saved metrics")
    return {"run": run, "metrics": saved}


def check_arms(
    labeller: dict, b: dict, c: dict, drawn: Path, changed: bool = False
) -> None:
    """The arms may differ only in the labeller's steps and in C's self-made
    labels, which must be the ones in `drawn`, the labeller's own file."""
    config = c["config"]
    if bool(config.get("small_unknown")) != changed:
        raise ValueError(f"arm C must {'' if changed else 'not '}have the change")
    shorter = {**config, "recipe": {**config["recipe"], "steps": LABELLER_STEPS}}
    hashes = {Path(i["path"]).name: i["sha256"] for i in c["inputs"]}
    for name, run, wanted in (("B", b, config), ("the labeller", labeller, shorter)):
        differ = [key for key in SHARED if run["config"][key] != wanted[key]]
        differ += [
            i["path"]
            for i in run["inputs"]
            if hashes.get(Path(i["path"]).name) != i["sha256"]
        ]
        if differ:
            raise ValueError(f"arm C and {name} differ in {differ}")
        if run["config"].get("labels_from"):
            raise ValueError("only arm C may train on self-made labels")
    sha = hashlib.sha256(drawn.read_bytes()).hexdigest()
    if (config.get("labels_from") or {}).get("predictions_sha256") != sha:
        raise ValueError(f"arm C did not learn from {drawn}")


def decide(
    gains: list[float], small_changes: list[float], changed: bool = False
) -> str:
    """The rule. Both lists hold C minus B, one value per seed."""
    if len(gains) != len(SEEDS) or len(small_changes) != len(SEEDS):
        raise ValueError(f"the rule is read on {len(SEEDS)} seeds, not {len(gains)}")
    if mean(gains) < MIN_GAIN:
        return "stop"
    if mean(small_changes) < 0:
        return "stop" if changed else "change"
    return "go"


def judge(
    camera: str,
    fold: str,
    trial: Path,
    baseline: Path,
    manifests: Path,
    changed: bool = False,
) -> dict:
    rows = []
    for seed in SEEDS:
        labeller_dir = trial / f"{camera}-{fold}-labeller-seed{seed}"
        dirs = {
            "labeller": labeller_dir,
            "b": baseline / f"{camera}-{fold}-1pct-600steps-seed{seed}",
            "c": trial / f"{camera}-{fold}-arm-c-seed{seed}",
        }
        runs = {k: load(d, camera, fold, seed, manifests) for k, d in dirs.items()}
        records = [runs[name]["run"] for name in ("labeller", "b", "c")]
        drawn = labeller_dir / "unlabelled_predictions.jsonl"
        check_arms(*records, drawn, changed)
        row: dict = {"seed": seed}
        for name, r in runs.items():
            overall = r["metrics"]["overall"]
            row[name] = {k: overall[k] for k in ("ap_iou25", "ap_iou50")}
            row[name]["recall_under_32px"] = small_recall(r["metrics"])
        rows.append(row)

    def change(key: str, base: str) -> list[float]:
        return [r["c"][key] - r[base][key] for r in rows]

    gains, small = change("ap_iou25", "b"), change("recall_under_32px", "b")
    return {
        "camera": camera,
        "fold": fold,
        "changed": changed,
        "verdict": decide(gains, small, changed),
        "gain_ap_iou25": mean(gains),
        "gain_ap_iou50": mean(change("ap_iou50", "b")),
        "gain_over_labeller_ap_iou25": mean(change("ap_iou25", "labeller")),
        "change_recall_under_32px": mean(small),
        "seeds": rows,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("camera", choices=("rgb", "thermal"))
    parser.add_argument("fold")
    parser.add_argument("--changed", action="store_true")
    parser.add_argument("--trial", type=Path, help="default: this trial's outputs")
    parser.add_argument(
        "--baseline", type=Path, default=Path("outputs/milestone-05-room-1pct")
    )
    parser.add_argument(
        "--manifests", type=Path, default=Path("data/manifests/wisard-full")
    )
    args = parser.parse_args(argv)
    plan = "milestone-05-trial-small" if args.changed else "milestone-05-trial"
    trial = args.trial or Path("outputs") / plan
    result = judge(
        args.camera, args.fold, trial, args.baseline, args.manifests, args.changed
    )
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
