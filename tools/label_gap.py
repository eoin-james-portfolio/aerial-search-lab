"""Milestone 2's stop line, after half of each few-label draw was tried (#441).

    uv run python tools/label_gap.py --camera rgb \
        --main <runs> --longer <runs> --fewer <runs>

The main runs hold few labels (60 pictures) and every label. The longer runs repeat
every label at 3,000 steps, and the fewer runs train on 30 pictures. The gap that
decides is every label in the main runs less 30 pictures, as fixed in the milestone's
Log before any of those scores. The other gaps are printed beside it and decide nothing.
"""

import argparse
import json
from pathlib import Path
from statistics import mean

from few_label_runs import code_of, load
from few_label_table import (
    MIN_GAP,
    PLACES,
    SEEDS,
    Group,
    repeats,
    spread,
    tables,
)

LENGTH = ("steps", "eval_every")
LONGER = 3000
# Steps of the main runs, chosen before them on the tuning pictures.
CHOSEN = {
    "rgb": {"few": 300, "every": 1000},
    "thermal": {"few": 1000, "every": 300},
}
# Options added after the main runs, with what the code did before them.
ADDED = {"optimiser": "sgd", "backbone_learning_rate": None}


def read(folder: Path, camera: str, labels: str, lists: Path) -> Group:
    """One camera's runs with one amount of labels, each checked and scored again."""
    runs: Group = {}
    for path in sorted(folder.rglob("run.json")):
        config = json.loads(path.read_text())["config"]
        if (config["camera"], config.get("labels")) != (camera, labels):
            continue
        (_, _, place, draw), run = load(path.parent, lists)
        if (place, draw) in runs:
            raise SystemExit(f"{path} repeats {labels}, {place}, draw {draw}")
        runs[place, draw] = run
    return runs


def settings(run: dict, *, length: bool = True) -> dict:
    """What a run was trained with."""
    recipe = ADDED | run["recipe"]
    kept = {k: v for k, v in recipe.items() if length or k not in LENGTH}
    return kept | {k: run.get(k) for k in ("weights", "tiling", "studied")}


def check(camera: str, groups: dict[str, Group]) -> None:
    """All runs are there, and groups differ only where the milestone says so."""
    wanted = {(p, s) for p in PLACES for s in SEEDS}
    for name, runs in groups.items():
        if set(runs) != wanted:
            missing = sorted(wanted - set(runs))
            raise SystemExit(f"{name}: {len(missing)} runs missing {missing[:4]}")
        if len({code_of(c) for c in {r["commit"] for r in runs.values()}}) > 1:
            raise SystemExit(f"{name}: the runs were made with different code")
        one = settings(next(iter(runs.values())))
        if any(settings(r) != one for r in runs.values()):
            raise SystemExit(f"{name}: runs used different settings")
    first = {name: next(iter(runs.values())) for name, runs in groups.items()}
    if settings(first["fewer"]) != settings(first["few"]):
        raise SystemExit("fewer and few differ in more than the labels")
    for name in ("every", "longer"):
        if settings(first[name], length=False) != settings(first["few"], length=False):
            raise SystemExit(f"{name} and few differ in more than the length")
    for name, steps in (CHOSEN[camera] | {"longer": LONGER}).items():
        if first[name]["recipe"]["steps"] != steps:
            raise SystemExit(f"the {name} runs are not {steps} steps long")


def report(camera: str, groups: dict[str, Group]) -> str:
    check(camera, groups)
    names = {
        "few": "60 pictures",
        "fewer": "30 pictures",
        "every": "every label",
        "longer": f"every label, {LONGER} steps",
    }
    lines = []
    for more, less in (
        ("every", "fewer"),
        ("longer", "fewer"),
        ("every", "few"),
        ("longer", "few"),
    ):
        each = [
            a - b
            for a, b in zip(repeats(groups[more]), repeats(groups[less]), strict=True)
        ]
        lines.append(f"{names[more]} less {names[less]}: {spread(each)}")
    gap = mean(repeats(groups["every"])) - mean(repeats(groups["fewer"]))
    stays = gap >= MIN_GAP - 1e-9  # an exact 5 must not fail on rounding
    ends = "the camera stays" if stays else "the camera leaves the comparison"
    commits = [
        f"{name}: {', '.join(sorted({r['commit'] for r in runs.values()}))}"
        for name, runs in groups.items()
    ]
    return "\n\n".join(
        [
            tables(["Labels"], [([names[n]], groups[n]) for n in names]),
            "People per 100 at 1 false alarm per picture, mean (lowest to highest "
            "repeat):\n" + "\n".join(lines),
            f"Stop line: {gap:+.3f} against {MIN_GAP:g}, {ends}",
            "Commits:\n" + "\n".join(commits),
        ]
    )


def collect(
    camera: str, main: Path, longer: Path, fewer: Path, lists: Path
) -> dict[str, Group]:
    return {
        "few": read(main, camera, "few", lists),
        "every": read(main, camera, "every", lists),
        "longer": read(longer, camera, "every", lists),
        "fewer": read(fewer, camera, "fewer", lists),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", choices=("rgb", "thermal"), required=True)
    for name in ("main", "longer", "fewer"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--lists", type=Path, default=Path("data/manifests/few-labels"))
    args = parser.parse_args()
    groups = collect(args.camera, args.main, args.longer, args.fewer, args.lists)
    print(f"Camera: {args.camera}\n\n{report(args.camera, groups)}")


if __name__ == "__main__":
    main()
