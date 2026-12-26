"""Is a new detector a win over an earlier one? (few-labels plan, "A win")

    uv run python tools/compare_detectors.py --camera rgb --before <runs> --after <runs>

Both folders hold few-label runs of one camera at the four check-up places, draws 7, 8
and 9; runs of another camera or with every label are left out. Each run is checked and
scored again from its saved marks. A win needs all three: at least 5 more people found
per 100 at 1 false alarm per picture, better at 3 of the 4 places, and ahead in each
repeat. Anything else is "no win shown".

Two DINOv2 detectors, one of them studied (milestone 4), may differ in nothing but the
study. `--only-study-differs` also refuses runs that forgot to start from one.
"""

import argparse
import json
from pathlib import Path
from statistics import mean

from few_label_runs import code_of, load
from few_label_table import MIN_GAP, PLACES, SEEDS, Group, by_place, repeats, tables

MIN_PLACES = 3
TIE = 1e-9  # people per 100: a smaller difference is rounding
CHECKS = {300: 100, 1000: 200, 3000: 500}  # planned steps between tuning checks
# How a detector is built and taught may differ. What it sees and how its marks are
# kept may not: tiles, batch, tuning pictures and the number of marks.
MAY_DIFFER = {"arch", "steps", "eval_every", "optimiser", "learning_rate"}
MAY_DIFFER |= {"backbone_learning_rate", "momentum", "weight_decay", "warmup_steps"}
MAY_DIFFER |= {"workers", "device", "weights", "studied"}
NO_EFFECT = {"workers"}  # how many processes read pictures


def fixed(recipe: dict) -> dict:
    return {k: v for k, v in recipe.items() if k not in MAY_DIFFER}


def setup(runs: Group) -> dict:
    """What the first run of a group was built from and taught with."""
    run = next(iter(runs.values()))
    studied = run.get("studied")
    if studied:  # each repeat has its own study run, checked by `one_study_a_draw`
        studied = {
            k: v for k, v in studied.items() if k not in ("seed", "weights_sha256")
        }
    kept = {"weights": run["weights"], "tiling": run["tiling"], "studied": studied}
    return {**run["recipe"], **kept}


def one_study_a_draw(runs: Group) -> bool:
    """Every draw starts from its own study run, the same one at each place."""
    used = {
        (s, r["studied"]["seed"], r["studied"]["weights_sha256"])
        for (_, s), r in runs.items()
    }
    right = all(draw == seed for draw, seed, _ in used)
    return right and len(used) == len({w for *_, w in used}) == len(SEEDS)


def one_detector(side: str, runs: Group) -> None:
    """Refuse runs that are not one detector at every place and draw."""
    wanted = {(p, s) for p in PLACES for s in SEEDS}
    if set(runs) != wanted:
        missing, extra = sorted(wanted - set(runs)), sorted(set(runs) - wanted)
        raise SystemExit(f"{side}: missing {missing}, extra {extra}")
    first = setup(runs)
    if any(setup({k: r}) != first for k, r in runs.items()):
        raise SystemExit(f"{side}: runs used different settings")
    if len({code_of(c) for c in {r["commit"] for r in runs.values()}}) > 1:
        raise SystemExit(f"{side}: runs were made with different code")
    if CHECKS.get(first["steps"]) != first["eval_every"]:
        raise SystemExit(f"{side}: more or fewer tuning checks than planned")
    if first["studied"] and not one_study_a_draw(runs):
        raise SystemExit(f"{side}: each draw needs its own study run")


def check(before: Group, after: Group, *, only_study: bool = False) -> None:
    """Each side is one detector, complete, and the two saw the same things."""
    one_detector("before", before)
    one_detector("after", after)
    old, new = fixed(setup(before)), fixed(setup(after))
    if old != new:
        names = sorted(k for k in old | new if old.get(k) != new.get(k))
        raise SystemExit(f"the detectors did not see the same: {names}")
    old, new = setup(before), setup(after)
    if only_study or (
        old["arch"] == new["arch"] and (old["studied"] or new["studied"])
    ):
        differs = {k for k in old | new if old.get(k) != new.get(k)} - NO_EFFECT
        if differs != {"studied"} or old["studied"]:
            raise SystemExit(f"only the study may differ, not {sorted(differs)}")


def name(runs: Group) -> str:
    first = setup(runs)
    return first["arch"] + (", studied" if first["studied"] else "")


def verdict(before: Group, after: Group) -> str:
    gains = [b - a for a, b in zip(repeats(before), repeats(after), strict=True)]
    old, new = by_place(before), by_place(after)
    better = [p for p in PLACES if new[p] - old[p] > TIE]
    tests = {
        f"at least {MIN_GAP:.0f} more people per 100: {mean(gains):+.2f}": (
            mean(gains) >= MIN_GAP - TIE  # an exact 5 must not fail on rounding
        ),
        f"better at {MIN_PLACES} of {len(PLACES)} places: {len(better)} "
        f"({', '.join(f'{p} {new[p] - old[p]:+.1f}' for p in PLACES)})": (
            len(better) >= MIN_PLACES
        ),
        "ahead in each repeat: "
        + ", ".join(f"draw {s} {g:+.2f}" for s, g in zip(SEEDS, gains, strict=True)): (
            min(gains) > TIE
        ),
    }
    lines = [f"- {'met' if ok else 'NOT met'}: {name}" for name, ok in tests.items()]
    names = " over ".join(name(side) for side in (after, before))
    end = "A win" if all(tests.values()) else "No win shown"
    return "\n".join([*lines, f"{names}: {end}"])


def report(before: Group, after: Group, *, only_study: bool = False) -> str:
    check(before, after, only_study=only_study)
    sides = (("before", before), ("after", after))
    named = [([side, name(runs)], runs) for side, runs in sides]
    old, new = setup(before), setup(after)
    differs = [
        f"- {k}: {old.get(k)} before, {new.get(k)} after"
        for k in sorted(old | new)
        if old.get(k) != new.get(k)
    ]
    for side, runs in sides:
        commits = sorted({r["commit"] for r in runs.values()})
        differs.append(f"- commits {side}: {', '.join(commits)}")
    parts = [
        tables(["", "Detector"], named),
        "\n".join(["What differs:", *differs]),
        "Time per picture and model size are measured elsewhere.",
        verdict(before, after),
    ]
    return "\n\n".join(parts)


def read(folder: Path, camera: str, lists: Path) -> Group:
    runs: Group = {}
    for path in sorted(folder.rglob("run.json")):
        config = json.loads(path.read_text())["config"]
        if (config["camera"], config.get("labels")) != (camera, "few"):
            continue
        (_, _, place, draw), run = load(path.parent, lists)
        if (place, draw) in runs:
            raise SystemExit(f"{path} repeats {place}, draw {draw}")
        runs[place, draw] = run
    return runs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", choices=("rgb", "thermal"), required=True)
    parser.add_argument("--before", type=Path, required=True)
    parser.add_argument("--after", type=Path, required=True)
    parser.add_argument("--lists", type=Path, default=Path("data/manifests/few-labels"))
    parser.add_argument("--only-study-differs", action="store_true")
    args = parser.parse_args()
    sides = (read(f, args.camera, args.lists) for f in (args.before, args.after))
    print(
        f"Camera: {args.camera}\n\n{report(*sides, only_study=args.only_study_differs)}"
    )


if __name__ == "__main__":
    main()
