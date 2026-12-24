"""Go or stop for one camera of the self-training trial (milestone 05, step 3).

    uv run python tools/self_training_verdict.py thermal 210417_MtErie

Arm C (labels plus self-made labels) against arm B (labels only), seeds 7, 8
and 9. Every run is checked and re-scored from its predictions first. The rule
is the milestone's Kill section: `stop`, `go`, or `change` (the gain holds but
small people are lost, so one change is allowed). A missing seed is an error.
"""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean

from aerial_search.evaluation.predictions import run_test_frames, score_file

SEEDS = (7, 8, 9)
MIN_GAIN = 0.02  # mean ap_iou25, C minus B
SMALL = ("very_tiny", "tiny", "small")  # the scorer's buckets under 32 px
FPPI = "1.0"  # false alarms per image at which small-person recall is read
CLEAN = {"status": "completed", "scratch": False, "dirty": "", "commit_on_main": True}
SHARED = ("method", "camera", "fold", "percent", "recipe", "tiling", "limit_frames")


def small_recall(metrics: dict) -> float:
    """Recall of people under 32 px, pooled over the size buckets."""
    buckets = [metrics["by_size"][name] for name in SMALL]
    buckets = [b for b in buckets if b["n_ground_truth"]]
    people = sum(b["n_ground_truth"] for b in buckets)
    if not people:
        raise ValueError("no person under 32 px, so the harm line cannot be read")
    found = sum(b["recall_at_fppi"][FPPI] * b["n_ground_truth"] for b in buckets)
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
    frames = run_test_frames(run_dir, run, manifests)
    report = score_file(run_dir / "test_predictions.jsonl", frames)
    if json.loads(json.dumps(report.to_dict())) != saved:
        raise ValueError(f"{run_dir}: the re-score differs from the saved metrics")
    return {"run": run, "metrics": saved}


def check_pair(b: dict, c: dict, labeller_dir: Path) -> None:
    """B and C may differ only in C's self-made labels, drawn by its labeller."""
    mine, theirs = c["run"]["config"], b["run"]["config"]
    differ = [key for key in SHARED if mine[key] != theirs[key]]
    if differ:
        raise ValueError(f"arms B and C differ in {differ}")
    hashes = {Path(i["path"]).name: i["sha256"] for i in c["run"]["inputs"]}
    for item in b["run"]["inputs"]:
        if hashes.get(Path(item["path"]).name) != item["sha256"]:
            raise ValueError(f"arms B and C read a different {item['path']}")
    if theirs.get("labels_from") or not mine.get("labels_from"):
        raise ValueError("only arm C may train on self-made labels")
    drawn = (labeller_dir / "unlabelled_predictions.jsonl").read_bytes()
    if hashlib.sha256(drawn).hexdigest() != mine["labels_from"]["predictions_sha256"]:
        raise ValueError(f"arm C did not learn from {labeller_dir}")


def decide(gains: list[float], small_changes: list[float]) -> str:
    """The rule. Both lists hold C minus B, one value per seed."""
    if len(gains) != len(SEEDS) or len(small_changes) != len(SEEDS):
        raise ValueError(f"the rule is read on {len(SEEDS)} seeds, not {len(gains)}")
    if mean(gains) < MIN_GAIN:
        return "stop"
    return "change" if mean(small_changes) < 0 else "go"


def judge(camera: str, fold: str, trial: Path, baseline: Path, manifests: Path) -> dict:
    rows = []
    for seed in SEEDS:
        labeller_dir = trial / f"{camera}-{fold}-labeller-seed{seed}"
        dirs = {
            "labeller": labeller_dir,
            "b": baseline / f"{camera}-{fold}-1pct-600steps-seed{seed}",
            "c": trial / f"{camera}-{fold}-arm-c-seed{seed}",
        }
        runs = {k: load(d, camera, fold, seed, manifests) for k, d in dirs.items()}
        check_pair(runs["b"], runs["c"], labeller_dir)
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
        "verdict": decide(gains, small),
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
    parser.add_argument(
        "--trial", type=Path, default=Path("outputs/milestone-05-trial")
    )
    parser.add_argument(
        "--baseline", type=Path, default=Path("outputs/milestone-05-room-1pct")
    )
    parser.add_argument(
        "--manifests", type=Path, default=Path("data/manifests/wisard-full")
    )
    args = parser.parse_args(argv)
    result = judge(args.camera, args.fold, args.trial, args.baseline, args.manifests)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
