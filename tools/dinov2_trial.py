"""DINOv2's small trial: which training length, and go on or stop (milestone 3).

    uv run python tools/dinov2_trial.py --camera rgb --before <runs> --after <trials>

`--before` holds the simple detector's finished few-label runs, `--after` DINOv2's trials
at three lengths. Both are read at the camera's hardest place and Baker, draws 7, 8 and
9, on the tuning pictures: people found per 100 at 1 false alarm per picture. The length
is the shortest within 1 person per 100 of the best. The rules were fixed before the first
trial (`milestones/few-labels/03-swap-in-dinov2.md`). Test pictures are never read.
"""

import argparse
import json
from pathlib import Path
from statistics import mean

from few_label_runs import CLEAN
from training_length import LENGTHS, choose, people_found, settings

PLACES = {"rgb": ("Carnation", "Baker"), "thermal": ("FHL", "Baker")}
SEEDS = (7, 8, 9)
DINOV2 = "fasterrcnn_dinov2_small"
TIE = 1e-9  # people per 100: a smaller difference is rounding

Scores = dict[int, dict[tuple[str, int], float]]  # length, then place and draw


def read(folder: Path, camera: str, lists: Path, *, dinov2: bool) -> Scores:
    """The score of each trial, refused unless all came from one clean set of runs."""
    scores: Scores = {}
    first: dict | None = None
    wanted = [(p, s) for p in PLACES[camera] for s in SEEDS]
    for path in sorted(folder.rglob("run.json")):
        run = json.loads(path.read_text())
        config, trial = run["config"], (run["fold"], run["seed"])
        kind = (config["camera"], config.get("labels"))
        if kind != (camera, "few") or trial not in wanted:
            continue
        if (config["recipe"]["arch"] == DINOV2) != dinov2:
            raise SystemExit(f"{path} is a run of the other detector")
        # A trial scores 20 test pictures only, which makes it a scratch run.
        clean = {k: v for k, v in CLEAN.items() if not (dinov2 and k == "scratch")}
        if any(run.get(k) != v for k, v in clean.items()):
            raise SystemExit(f"{path} is not a clean, finished run from main")
        first = first or settings(run)
        if settings(run) != first:
            raise SystemExit(f"{path} used other settings than the earlier runs")
        row = scores.setdefault(config["recipe"]["steps"], {})
        if trial in row:
            raise SystemExit(f"{path} repeats a run")
        row[trial] = people_found(path.parent, run, lists)
    lengths = set(LENGTHS) if dinov2 else set(scores)
    complete = all(set(row) == set(wanted) for row in scores.values())
    if set(scores) != lengths or not complete or (not dinov2 and len(scores) != 1):
        have = {n: sorted(row) for n, row in scores.items()}
        raise SystemExit(f"{folder}: runs are missing or too many: {have}")
    return scores


def report(before: Scores, after: Scores) -> str:
    ((length, simple),) = before.items()
    rows = [(f"simple detector, {length} steps", simple)]
    rows += [(f"DINOv2, {n} steps", after[n]) for n in sorted(after)]
    trials = sorted(simple)
    head = ["Detector", *(f"{p}, draw {s}" for p, s in trials), "Mean"]
    lines = ["| " + " | ".join(r) + " |" for r in (head, ["---"] * len(head))]
    for name, row in rows:
        cells = [f"{row[t]:.1f}" for t in trials]
        lines.append(f"| {name} | {' | '.join(cells)} | {mean(row.values()):.1f} |")
    chosen = choose(after, trials)
    gain = mean(after[chosen][t] - simple[t] for t in trials)
    end = "go on to the full score" if gain > TIE else "stop line met: no more people"
    return "\n".join([*lines, "", f"{chosen} steps chosen, {gain:+.2f} per 100: {end}"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", choices=tuple(PLACES), required=True)
    parser.add_argument("--before", type=Path, required=True)
    parser.add_argument("--after", type=Path, required=True)
    parser.add_argument("--lists", type=Path, default=Path("data/manifests/few-labels"))
    args = parser.parse_args()
    before = read(args.before, args.camera, args.lists, dinov2=False)
    after = read(args.after, args.camera, args.lists, dinov2=True)
    print(f"Camera: {args.camera}, tuning pictures\n\n{report(before, after)}")


if __name__ == "__main__":
    main()
