"""DINOv2's small trial: which training length, and go on or stop (milestone 3).

    uv run python tools/dinov2_trial.py --camera rgb --before <runs> --after <trials>

`--before` holds the simple detector's finished few-label runs, `--after` DINOv2's trials
at three lengths. Both are read at the camera's hardest place and Baker, draws 7, 8 and
9, on the tuning pictures: people found per 100 at 1 false alarm per picture. The length
is the shortest within 1 person per 100 of the best. If that one does not beat the simple
detector and another does, it is the shortest that does. If none does, one change is
allowed; `--attempt 2` then reads the trials made after it. The rules were fixed before
the first trial (`milestones/few-labels/03-swap-in-dinov2.md`). Test pictures are never
read.
"""

import argparse
import json
from collections.abc import Collection
from pathlib import Path
from statistics import mean

from compare_detectors import CHECKS, TIE, fixed
from few_label_runs import CLEAN, check_study
from training_length import LENGTHS, choose, people_found, settings

PLACES = {"rgb": ("Carnation", "Baker"), "thermal": ("FHL", "Baker")}
SEEDS = (7, 8, 9)
DINOV2 = "fasterrcnn_dinov2_small"
FAILED = {
    1: "no length finds more people: make the one change and try again",
    2: "stop line met: no length finds more people after the one change",
}

Scores = dict[int, dict[tuple[str, int], float]]  # length, then place and draw


def read(
    folder: Path,
    camera: str,
    lists: Path,
    *,
    dinov2: bool,
    lengths: Collection[int] = LENGTHS,
    studied: bool = False,
) -> tuple[Scores, dict]:
    """Each trial's score and the shared settings, refused unless all are one set.

    `studied` trials started from study runs (milestone 4), each draw from its own.
    """
    scores: Scores = {}
    first: dict = {}
    studies: dict[int, dict] = {}
    wanted = [(p, s) for p in PLACES[camera] for s in SEEDS]
    for path in sorted(folder.rglob("run.json")):
        run = json.loads(path.read_text())
        config, trial = run["config"], (run["fold"], run["seed"])
        kind = (config["camera"], config.get("labels"))
        if kind != (camera, "few") or trial not in wanted:
            continue
        recipe = config["recipe"]
        if (recipe["arch"] == DINOV2) != dinov2:
            raise SystemExit(f"{path} is a run of the other detector")
        study = config.get("studied")
        if bool(study) != studied:
            raise SystemExit(f"{path} did not start from the weights it should")
        if study:
            check_study(study, camera, trial[1])
        # A trial scores 20 test pictures only, which makes it a scratch run.
        clean = {k: v for k, v in CLEAN.items() if not (dinov2 and k == "scratch")}
        if any(run.get(k) != v for k, v in clean.items()):
            raise SystemExit(f"{path} is not a clean, finished run from main")
        if CHECKS.get(recipe["steps"]) != recipe["eval_every"]:
            raise SystemExit(f"{path} had more or fewer tuning checks than planned")
        used = settings(run) | {"weights": config["weights"]}
        first = first or used
        if used != first:
            raise SystemExit(f"{path} used other settings than the earlier runs")
        row = scores.setdefault(recipe["steps"], {})
        if trial in row:
            raise SystemExit(f"{path} repeats a run")
        row[trial] = people_found(path.parent, run, lists)
        if study:
            kept = {k: v for k, v in study.items() if k != "seed"}
            if studies.setdefault(trial[1], kept) != kept:
                raise SystemExit(f"{path} started from another study run")
    planned = set(lengths) if dinov2 else set(scores)
    complete = all(set(row) == set(wanted) for row in scores.values())
    if set(scores) != planned or not complete or (not dinov2 and len(scores) != 1):
        have = {n: sorted(row) for n, row in scores.items()}
        raise SystemExit(f"{folder}: runs are missing or too many: {have}")
    if studied:
        if len({s["weights_sha256"] for s in studies.values()}) != len(SEEDS):
            raise SystemExit(f"{folder}: the draws share a study run")
        if len({s["commit"] for s in studies.values()}) != 1:
            raise SystemExit(f"{folder}: the study runs were made with different code")
        first["studies"] = studies
    return scores, first


def check(before: dict, after: dict) -> None:
    """The two detectors saw the same tiles, batches and tuning pictures."""
    old, new = ({**fixed(s["recipe"]), "tiling": s["tiling"]} for s in (before, after))
    if old != new:
        names = sorted(k for k in old | new if old.get(k) != new.get(k))
        raise SystemExit(f"the detectors did not see the same: {names}")


def report(before: Scores, after: Scores, attempt: int = 1) -> str:
    ((length, simple),) = before.items()
    rows = [(f"simple detector, {length} steps", simple)]
    rows += [(f"DINOv2, {n} steps", after[n]) for n in sorted(after)]
    trials = sorted(simple)
    head = ["Detector", *(f"{p}, draw {s}" for p, s in trials), "Mean"]
    lines = ["| " + " | ".join(r) + " |" for r in (head, ["---"] * len(head))]
    for name, row in rows:
        cells = [f"{row[t]:.1f}" for t in trials]
        lines.append(f"| {name} | {' | '.join(cells)} | {mean(row.values()):.1f} |")
    gains = {n: mean(row[t] - simple[t] for t in trials) for n, row in after.items()}
    better = [n for n, gain in gains.items() if gain > TIE]
    if not better:
        return "\n".join([*lines, "", FAILED[attempt]])
    chosen = choose(after, trials)
    chosen = chosen if chosen in better else min(better)
    end = (
        f"{chosen} steps chosen, {gains[chosen]:+.2f} per 100: go on to the full score"
    )
    return "\n".join([*lines, "", end])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", choices=tuple(PLACES), required=True)
    parser.add_argument("--before", type=Path, required=True)
    parser.add_argument("--after", type=Path, required=True)
    parser.add_argument("--attempt", type=int, choices=tuple(FAILED), default=1)
    parser.add_argument("--lists", type=Path, default=Path("data/manifests/few-labels"))
    args = parser.parse_args()
    before, old = read(args.before, args.camera, args.lists, dinov2=False)
    after, new = read(args.after, args.camera, args.lists, dinov2=True)
    check(old, new)
    print(f"Camera: {args.camera}, tuning pictures, attempt {args.attempt}")
    print("DINOv2's settings:", json.dumps(new["recipe"]))
    print(f"\n{report(before, after, args.attempt)}")


if __name__ == "__main__":
    main()
