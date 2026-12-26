"""Pick a training length from the few-label trials (few-labels milestone 2).

    uv run python tools/training_length.py <folder of run directories>

For each camera and amount of labels: people found at 1 false alarm per picture on
the tuning pictures, mean of the places. The rule was fixed before the first trial
(`milestones/few-labels/02-first-tool.md`): the shortest length within 1 person per
100 of the best. Test pictures are never read.
"""

import argparse
import hashlib
import json
from collections import defaultdict
from collections.abc import Collection
from pathlib import Path
from statistics import mean

from aerial_search.evaluation.alert_level import alert_level, scores_at
from aerial_search.evaluation.predictions import (
    complete_predictions,
    read_model_id,
    truths,
)
from few_label_runs import code_of

PLACES = {"MtErie", "Baker"}
LENGTHS = (300, 1000, 3000)
SEED = 7
MARGIN = 1.0  # people per 100


def people_found(run_dir: Path, run: dict, lists: Path) -> float:
    """People found per 100 on the run's tuning pictures at 1 false alarm per picture."""
    (source,) = (i for i in run["inputs"] if "validation_draw" in i["path"])
    data = (lists / Path(*Path(source["path"]).parts[-3:])).read_bytes()
    if hashlib.sha256(data).hexdigest() != source["sha256"]:
        raise ValueError(f"{run_dir}: the tuning list here is not the run's")
    records = [json.loads(line) for line in data.decode().splitlines()]
    marks_file = run_dir / "validation_predictions.jsonl"
    if read_model_id(marks_file) != run["model_id"]:
        raise ValueError(f"{marks_file} was not made by this run's model")
    found = complete_predictions(marks_file, records)
    pictures, marks = truths(records), list(found.values())
    score = scores_at(pictures, marks, alert_level(pictures, marks, 1.0))
    return 100 * score["found"] / score["people"]


def choose(scores: dict, trials: Collection = PLACES) -> int:
    """The shortest length within `MARGIN` of the best mean over the trials."""
    wanted = set(trials)
    if set(scores) != set(LENGTHS) or any(set(s) != wanted for s in scores.values()):
        raise ValueError(f"a trial is missing: {scores}")
    means = {length: mean(s.values()) for length, s in scores.items()}
    return min(n for n, m in means.items() if m >= max(means.values()) - MARGIN)


def settings(run: dict) -> dict:
    """What must be equal within a camera: all but the length and the labels."""
    varies = ("steps", "eval_every")
    recipe = {k: v for k, v in run["config"]["recipe"].items() if k not in varies}
    return {
        "recipe": recipe,
        "tiling": run["config"]["tiling"],
        "code": code_of(run["commit"]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path)
    parser.add_argument("--lists", type=Path, default=Path("data/manifests/few-labels"))
    args = parser.parse_args()
    table: dict = defaultdict(lambda: defaultdict(dict))
    same: dict[str, dict] = {}
    for path in sorted(args.runs.rglob("run.json")):
        run = json.loads(path.read_text())
        config = run["config"]
        camera, steps, place = config["camera"], config["recipe"]["steps"], run["fold"]
        if run["status"] != "completed" or run["dirty"] or run["seed"] != SEED:
            raise SystemExit(f"{path} is not a finished, clean trial of draw {SEED}")
        if settings(run) != same.setdefault(camera, settings(run)):
            raise SystemExit(f"{path} used other settings than the earlier trials")
        row = table[camera, config["labels"]][steps]
        if place in row:
            raise SystemExit(f"{path} repeats a trial")
        row[place] = people_found(path.parent, run, args.lists)
    undecided = []
    for group in ((c, n) for c in ("rgb", "thermal") for n in ("few", "every")):
        for steps, places in sorted(table[group].items()):
            row = "  ".join(f"{p} {v:.1f}" for p, v in sorted(places.items()))
            print(*group, f"{steps}: {row}  mean {mean(places.values()):.1f}")
        try:
            print(*group, f"-> {choose(table[group])} steps")
        except ValueError:
            undecided.append(" ".join(group))
    if undecided:
        raise SystemExit(f"no choice yet, trials are missing: {', '.join(undecided)}")


if __name__ == "__main__":
    main()
