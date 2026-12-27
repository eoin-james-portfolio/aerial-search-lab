"""Load a finished few-label run for a comparison, or refuse it (few-labels plan)."""

import hashlib
import json
import subprocess
from dataclasses import asdict
from pathlib import Path

from aerial_search.data.few_labels import TRAIN, load_lists
from aerial_search.evaluation.alert_level import FILENAME, both_levels
from aerial_search.evaluation.predictions import (
    complete_predictions,
    read_model_id,
    truths,
)
from finetuned_detector.study import Settings

CLEAN = {"status": "completed", "scratch": False, "dirty": "", "commit_on_main": True}
RUN_FILES = ("pyproject.toml", "uv.lock")

# Milestone 4's study runs, as its file fixes them before the first one that counts.
STUDY_BATCH = 32

Key = tuple[str, str, str, int]  # camera, labels, place, draw


def code_of(commit: str) -> str:
    """The Git ids of what a run executes: tests, tools and documents may differ."""
    listing = ["git", "ls-tree", "-r", commit, "--", "shared", "projects", "uv.lock"]
    files = subprocess.run(listing, capture_output=True, text=True, check=True).stdout
    kept = [x for x in files.splitlines() if "/src/" in x or x.endswith(RUN_FILES)]
    if not kept:
        raise ValueError(f"{commit} holds no code to compare")
    return "\n".join(kept)


def on_main(commit: str) -> bool:
    asked = ["git", "merge-base", "--is-ancestor", commit, "origin/main"]
    return subprocess.run(asked, capture_output=True, check=False).returncode == 0


def check_study(study: dict, camera: str, draw: int) -> None:
    """Refuse a study run that is not the planned kind, for this camera and draw."""
    planned = {"camera": camera, "seed": draw, "batch": STUDY_BATCH}
    planned["settings"] = json.loads(json.dumps(asdict(Settings())))
    wrong = {k: study.get(k) for k, v in planned.items() if study.get(k) != v}
    if wrong:
        raise SystemExit(f"draw {draw} did not start from its planned study: {wrong}")
    if not on_main(study["commit"]):
        raise SystemExit(f"the study's commit {study['commit']} is not on main")


def load(run_dir: Path, lists: Path) -> tuple[Key, dict]:
    """A run's key and scores, refused unless it is clean and scores the same again."""
    run = json.loads((run_dir / "run.json").read_text())
    config = run["config"]
    wrong = {k: run.get(k) for k, v in CLEAN.items() if run.get(k) != v}
    if wrong:
        raise SystemExit(f"{run_dir} is not a clean, finished run from main: {wrong}")
    key = (config["camera"], config["labels"], run["fold"], run["seed"])
    if key[1] == "fewer" and config["images"]["train"] != TRAIN // 2:
        raise SystemExit(f"{run_dir} did not train on half a draw")
    if config.get("studied"):
        check_study(config["studied"], key[0], key[3])
    records = load_lists(lists, key[0], key[2], key[3], every_label=key[1] == "every")
    for source in run["inputs"]:  # the lists here are the pinned ones
        here = lists / Path(*Path(source["path"]).parts[-3:])
        if hashlib.sha256(here.read_bytes()).hexdigest() != source["sha256"]:
            raise SystemExit(f"{run_dir} read another {here}")
    pairs = []
    for role, name in (("validation", "validation"), ("test", "test")):
        path = run_dir / f"{name}_predictions.jsonl"
        if read_model_id(path) != run["model_id"]:
            raise SystemExit(f"{path} was not made by this run's model")
        marks = complete_predictions(path, records[role])
        pairs.append((truths(records[role]), list(marks.values())))
    scores = json.loads(json.dumps(both_levels(*pairs)))
    if scores != json.loads((run_dir / FILENAME).read_text()):
        raise SystemExit(f"{run_dir} does not give its saved scores again")
    kept = {k: config.get(k) for k in ("recipe", "weights", "tiling", "studied")}
    return key, {"scores": scores, "commit": run["commit"], **kept}
