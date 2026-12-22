"""Recall of the faintest and brightest quarter of people in thermal frames (#324).

People of 16 px or more, recall at 1 false alarm per image; definitions in
`aerial_search.evaluation.contrast`. Give finished runs of one fold, one per
seed, or `--fold` alone for the spread of contrast, which reads no prediction.

    uv run python tools/contrast_recall.py outputs/<run> outputs/<run> ...
    uv run python tools/contrast_recall.py --fold 210924_FHL
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from aerial_search.data.folds import TEST, view_dir
from aerial_search.data.records import load_split
from aerial_search.evaluation.contrast import MIN_SIZE, people, quarter_recall


def compare_runs(runs: list[Path], manifests: Path, data_root: Path) -> None:
    results = [quarter_recall(run, data_root, manifests) for run in runs]
    if len({r["fold"] for r in results}) > 1 or len({r["seed"] for r in results}) < len(
        results
    ):
        raise SystemExit("give runs of one fold, one per seed")
    if any(r["config"] != results[0]["config"] for r in results):
        raise SystemExit("the runs differ in more than their seed")
    print("| run | faintest (n) | brightest (n) | faintest / brightest | everyone |")
    print("|---|---|---|---|---|")
    for run, r in zip(runs, results, strict=True):
        print(
            f"| {run.name}{' (scratch)' if r['scratch'] else ''} "
            f"| {r['faint']:.3f} ({r['n_faint']}) | {r['bright']:.3f} "
            f"({r['n_bright']}) | {ratio(r['faint'], r['bright'])} "
            f"| {r['everyone']:.3f} |"
        )
    values = [[r[k] for r in results] for k in ("faint", "bright", "everyone")]
    means = [float(np.mean(v)) for v in values]
    cells = [
        f"{m:.3f} ({min(v):.3f} to {max(v):.3f})"
        for m, v in zip(means, values, strict=True)
    ]
    cells.insert(2, ratio(means[0], means[1]))
    print(f"| mean (range), {len(runs)} seeds | " + " | ".join(cells) + " |")
    print(f"\nLeft out, no ground around them: {results[0]['no_contrast']}.")
    print("The claim holds if the last ratio, mean over mean, is under 0.5.")


def ratio(faint: float, bright: float) -> str:
    return f"{faint / bright:.3f}" if bright > 0 else "n/a"


def describe(fold: str, manifests: Path, data_root: Path) -> None:
    path = view_dir(manifests / "folds", fold, "thermal") / TEST
    sizes, contrasts = people(load_split(path, fold=fold, role="test"), data_root)
    unknown = np.isnan(contrasts)
    print(f"Left out, no ground around them: {unknown.sum()}.\n")
    sizes, contrasts = sizes[~unknown], contrasts[~unknown]
    print("| people | n | min | 10% | 25% | median | 75% | 90% | max | 0 or less |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    large = sizes >= MIN_SIZE
    for name, group in (("under", ~large), ("at least", large)):
        values = contrasts[group]
        spread = np.percentile(values, [0, 10, 25, 50, 75, 90, 100])
        cells = [str(len(values)), *(f"{v:.1f}" for v in spread)]
        cells.append(f"{(values <= 0).mean():.1%}")
        print(f"| {name} {MIN_SIZE:.0f} px | " + " | ".join(cells) + " |")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("runs", type=Path, nargs="*", help="finished run directories")
    parser.add_argument("--fold", metavar="SITE_DAY", help="contrast only, no runs")
    parser.add_argument(
        "--manifests", type=Path, default=Path("data/manifests/wisard-full")
    )
    parser.add_argument("--data-root", type=Path, default=Path("data/raw/wisard-full"))
    args = parser.parse_args()
    if bool(args.runs) == bool(args.fold):
        parser.error("give either run directories or --fold")
    if args.fold:
        describe(args.fold, args.manifests, args.data_root)
    else:
        compare_runs(args.runs, args.manifests, args.data_root)


if __name__ == "__main__":
    main()
