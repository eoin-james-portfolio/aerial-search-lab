"""Is a new detector a win over an earlier one? (few-labels plan, "A win")

    uv run python tools/compare_detectors.py --camera rgb --before <runs> --after <runs>

Both folders hold few-label runs of one camera at the four check-up places, draws 7, 8
and 9; runs of another camera or with every label are left out. Each run is checked and
scored again from its saved marks. A win needs all three: at least 5 more people found
per 100 at 1 false alarm per picture, better at 3 of the 4 places, and ahead in each
repeat. Anything else is "no win shown".
"""

import argparse
import json
from pathlib import Path
from statistics import mean

from few_label_runs import code_of, load
from few_label_table import MIN_GAP, PLACES, SEEDS, Group, by_place, repeats, tables

MIN_PLACES = 3
# How a detector is built and taught may differ. What it sees and how its marks are
# kept may not: tiles, batch, tuning pictures and the number of marks.
MAY_DIFFER = {"arch", "steps", "eval_every", "optimiser", "learning_rate"}
MAY_DIFFER |= {"backbone_learning_rate", "momentum", "weight_decay", "warmup_steps"}
MAY_DIFFER |= {"workers", "device"}


def fixed(recipe: dict) -> dict:
    return {k: v for k, v in recipe.items() if k not in MAY_DIFFER}


def check(before: Group, after: Group) -> None:
    """Each side is one detector, complete, and the two saw the same things."""
    wanted = {(p, s) for p in PLACES for s in SEEDS}
    for side, runs in (("before", before), ("after", after)):
        if set(runs) != wanted:
            missing, extra = sorted(wanted - set(runs)), sorted(set(runs) - wanted)
            raise SystemExit(f"{side}: missing {missing}, extra {extra}")
        first = next(iter(runs.values()))["recipe"]
        if any(r["recipe"] != first for r in runs.values()):
            raise SystemExit(f"{side}: runs used different settings")
        if len({code_of(c) for c in {r["commit"] for r in runs.values()}}) > 1:
            raise SystemExit(f"{side}: runs were made with different code")
    old, new = (fixed(next(iter(r.values()))["recipe"]) for r in (before, after))
    if old != new:
        names = sorted(k for k in old | new if old.get(k) != new.get(k))
        raise SystemExit(f"the detectors did not see the same: {names}")


def verdict(before: Group, after: Group) -> str:
    gains = [b - a for a, b in zip(repeats(before), repeats(after), strict=True)]
    old, new = by_place(before), by_place(after)
    better = [p for p in PLACES if new[p] > old[p]]
    tests = {
        f"at least {MIN_GAP:.0f} more people per 100: {mean(gains):+.2f}": (
            mean(gains) >= MIN_GAP - 1e-9  # an exact 5 must not fail on rounding
        ),
        f"better at {MIN_PLACES} of {len(PLACES)} places: {len(better)} "
        f"({', '.join(f'{p} {new[p] - old[p]:+.1f}' for p in PLACES)})": (
            len(better) >= MIN_PLACES
        ),
        "ahead in each repeat: "
        + ", ".join(f"draw {s} {g:+.2f}" for s, g in zip(SEEDS, gains, strict=True)): (
            min(gains) > 0
        ),
    }
    lines = [f"- {'met' if ok else 'NOT met'}: {name}" for name, ok in tests.items()]
    return "\n".join([*lines, "A win" if all(tests.values()) else "No win shown"])


def report(before: Group, after: Group) -> str:
    check(before, after)
    sides = (("before", before), ("after", after))
    named = [
        ([side, next(iter(runs.values()))["recipe"]["arch"]], runs)
        for side, runs in sides
    ]
    return tables(["", "Detector"], named) + "\n\n" + verdict(before, after)


def read(folder: Path, camera: str, lists: Path) -> Group:
    runs: Group = {}
    for path in sorted(folder.rglob("run.json")):
        config = json.loads(path.read_text())["config"]
        if (config["camera"], config["labels"]) != (camera, "few"):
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
    args = parser.parse_args()
    sides = (read(f, args.camera, args.lists) for f in (args.before, args.after))
    print(report(*sides))


if __name__ == "__main__":
    main()
