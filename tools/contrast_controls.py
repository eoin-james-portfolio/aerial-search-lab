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

SIZES = [8, 12, 16, 24, 32]  # sqrt(box area), source pixels
CONTRASTS = [5, 10, 20, 30, 45, 60]  # grey levels


def cells(run: dict) -> np.ndarray:
    size = np.digitize(run["size"], SIZES)
    return size * (len(CONTRASTS) + 1) + np.digitize(run["contrast"], CONTRASTS)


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
        value, has_cell = contrast.expected_recall((cells(a), a["found"]), cells(b))
        expected.append(value)
        actual.append(float(b["found"][has_cell].mean()))
        covered.append(float(has_cell.mean()))
    print(row("source, everyone", [r["everyone"] for r in source]))
    print(row("target, expected from size and contrast", expected))
    print(row("target, actual, same people", actual))
    print(row("target, everyone", [r["everyone"] for r in target]))
    print(f"\nPeople in the within-flight check: {inside[0][2]}.")
    print(f"Target people with a matching source cell: {np.mean(covered):.1%}.")


if __name__ == "__main__":
    main()
