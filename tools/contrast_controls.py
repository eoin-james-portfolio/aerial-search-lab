"""Do size and contrast explain who is missed? Checks on the contrast claim (#324).

1. Within one flight and size range, are faint people still found less often?
2. If people of the target site were found as often as people of the same size
   and contrast at the source site, what would its recall be, and what is it?

    uv run python tools/contrast_controls.py --source outputs/<run> ... --target outputs/<run> ...

One run per seed on each side, in the same order. Recall at 1 false alarm per
image; definitions in `aerial_search.evaluation.contrast`.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from aerial_search.evaluation import contrast

SIZES = [6, 8, 10, 12, 16, 24, 32]  # sqrt(box area), source pixels
CONTRASTS = [8, 16, 30, 45, 60]  # grey levels
BLOCK = 100  # neighbouring frames kept together in the interval


def cells(run: dict) -> np.ndarray:
    size = np.digitize(run["size"], SIZES)
    return size * (len(CONTRASTS) + 1) + np.digitize(run["contrast"], CONTRASTS)


def check(runs: list[dict]) -> str:
    """The one fold these runs share; they may differ only in their seed."""
    if len({r["fold"] for r in runs}) > 1 or len({r["seed"] for r in runs}) < len(runs):
        raise SystemExit("give runs of one fold on each side, one per seed")
    return runs[0]["fold"]


def recipe(run: dict) -> dict:
    return {k: v for k, v in run["config"].items() if k not in ("fold", "images")}


def row(name: str, values: list[float]) -> str:
    return (
        f"| {name} | {np.mean(values):.3f} | {min(values):.3f} to {max(values):.3f} |"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--source", type=Path, nargs="+", required=True)
    parser.add_argument("--target", type=Path, nargs="+", required=True)
    parser.add_argument(
        "--manifests", type=Path, default=Path("data/manifests/wisard-full")
    )
    parser.add_argument("--data-root", type=Path, default=Path("data/raw/wisard-full"))
    args = parser.parse_args()
    source, target = (
        [contrast.run_people(p, args.data_root, args.manifests) for p in paths]
        for paths in (args.source, args.target)
    )
    if [r["seed"] for r in source] != [r["seed"] for r in target]:
        parser.error("give the same seeds on both sides, in the same order")

    names = check(source), check(target)
    if names[0] == names[1]:
        parser.error("source and target are the same fold")
    if any(recipe(r) != recipe(source[0]) for r in source + target):
        parser.error("the runs differ in more than their fold and seed")
    print(f"Source {names[0]}, target {names[1]}, {len(source)} seeds.\n")
    print("| Recall at 1 false alarm per image | mean | range over seeds |")
    print("|---|---|---|")
    inside = []
    for run in source:
        large = (run["size"] >= contrast.MIN_SIZE) & ~np.isnan(run["contrast"])
        ranges = np.digitize(run["size"][large], SIZES).astype(str)
        strata = np.char.add(np.char.add(run["flight"][large], " "), ranges)
        inside.append(
            contrast.stratified_recall(
                run["contrast"][large], run["found"][large], strata
            )
        )
    print(
        row("source, faintest quarter in its flight and size", [i[0] for i in inside])
    )
    print(
        row("source, brightest quarter in its flight and size", [i[1] for i in inside])
    )
    expected, actual, covered = [], [], []
    for a, b in zip(source, target, strict=True):
        known, there = ~np.isnan(a["contrast"]), ~np.isnan(b["contrast"])
        value, has_cell = contrast.expected_recall(
            (cells(a)[known], a["found"][known]), cells(b)[there]
        )
        expected.append(value)
        actual.append(float(b["found"][there][has_cell].mean()))
        covered.append(float(has_cell.mean()))
    print(row("source, everyone", [r["everyone"] for r in source]))
    print(row("target, expected from size and contrast", expected))
    print(row("target, actual, same people", actual))
    print(row("target, everyone", [r["everyone"] for r in target]))
    # Tiny people are missed at every site, so they can hide a gap among the rest.
    for name, large in (("under 16 px", False), ("16 px or more", True)):
        pairs = []
        try:
            for a, b in zip(source, target, strict=True):
                known = ~np.isnan(a["contrast"])
                group = ~np.isnan(b["contrast"]) & (
                    (b["size"] >= contrast.MIN_SIZE) == large
                )
                value, has_cell = contrast.expected_recall(
                    (cells(a)[known], a["found"][known]), cells(b)[group]
                )
                pairs.append((value, float(b["found"][group][has_cell].mean())))
        except ValueError as error:
            print(f"| target {name} | {error} | |")
            continue
        print(row(f"target {name}, expected", [p[0] for p in pairs]))
        print(row(f"target {name}, actual", [p[1] for p in pairs]))
    first = source[0]
    found = np.mean([r["found"] for r in source], axis=0)
    large = (first["size"] >= contrast.MIN_SIZE) & ~np.isnan(first["contrast"])
    faint, bright = contrast.quarters(first["contrast"][large])
    blocks = np.char.add(
        np.char.add(first["flight"][large], " "),
        (first["image"][large] // BLOCK).astype(str),
    )
    low, high = contrast.ratio_interval(faint, bright, found[large], blocks)
    ratio = found[large][faint].mean() / found[large][bright].mean()
    print(f"\nSource, faintest over brightest quarter: {ratio:.2f}")
    print(
        f"95% interval over {len(set(blocks))} blocks of frames: {low:.2f} to {high:.2f}"
    )
    print("\n| Source size | people | faintest over brightest quarter |\n|---|---|---|")
    for start, end in ((16, 20), (20, 24), (24, 32), (32, np.inf)):
        group = large & (first["size"] >= start) & (first["size"] < end)
        try:
            faint, bright = contrast.quarters(first["contrast"][group])
            value = f"{found[group][faint].mean() / found[group][bright].mean():.2f}"
        except (ValueError, ZeroDivisionError):
            value = "too few people"
        print(f"| {start} to {end} px | {group.sum()} | {value} |")
    print(f"\nPeople in the within-flight check: {inside[0][2]}.")
    unknown = [int(np.isnan(r["contrast"]).sum()) for r in (source[0], target[0])]
    print(f"Left out, no ground around them: {unknown[0]} source, {unknown[1]} target.")
    print(f"Target people with a matching source cell: {np.mean(covered):.1%}.")


if __name__ == "__main__":
    main()
