"""The scores to beat: few-labels milestone 2's results table.

    uv run python tools/few_label_table.py <folder of run directories>

Two cameras, four check-up places, three repeats, two amounts of labels. Every run is
checked and scored again from its saved marks first. People found are per 100, at
overlap 0.25 unless stated. A repeat is the mean of the four places; the spread is the
lowest and highest of the three repeats. A missing run is an error, so a table is never
made from part of them. Time per picture and model size are measured elsewhere.
"""

import argparse
from pathlib import Path
from statistics import mean

from few_label_runs import Key, code_of, load

CAMERAS, LABELS = ("rgb", "thermal"), ("few", "every")
PLACES = ("MtErie", "Carnation", "FHL", "Baker")
SEEDS = (7, 8, 9)
MIN_GAP = 5.0  # people per 100, every label over few labels: the Kill line

Runs = dict[Key, dict]


def found(
    run: dict, budget: str = "1.0", cut: str = "test_level", what="found"
) -> float:
    score = run["scores"][budget][cut]
    return 100 * score[what] / score["people"]


def repeats(runs: Runs, camera: str, labels: str, **how: str) -> list[float]:
    """The mean of the four places, for each repeat."""
    return [
        mean(found(runs[camera, labels, place, seed], **how) for place in PLACES)
        for seed in SEEDS
    ]


def spread(values: list[float]) -> str:
    return f"{mean(values):.1f} ({min(values):.1f} to {max(values):.1f})"


def check(runs: Runs) -> None:
    """Every run is there, and runs differ only where the plan says so."""
    wanted = {
        (c, n, p, s) for c in CAMERAS for n in LABELS for p in PLACES for s in SEEDS
    }
    if set(runs) != wanted:
        missing, extra = sorted(wanted - set(runs)), sorted(set(runs) - wanted)
        raise SystemExit(
            f"{len(missing)} runs missing {missing[:4]}, extra {extra[:4]}"
        )
    if len({code_of(c) for c in {r["commit"] for r in runs.values()}}) > 1:
        raise SystemExit("the runs were made with different code")
    for camera in CAMERAS:
        mine = {k: r["recipe"] for k, r in runs.items() if k[0] == camera}
        for labels in LABELS:
            used = [r for k, r in mine.items() if k[1] == labels]
            if any(r != used[0] for r in used):
                raise SystemExit(f"{camera} {labels}: runs used different settings")
        shared = [
            {k: v for k, v in r.items() if k not in ("steps", "eval_every")}
            for r in mine.values()
        ]
        if any(r != shared[0] for r in shared):
            raise SystemExit(f"{camera}: few and every differ in more than length")


def table(header: list[str], rows: list[list[str]]) -> list[str]:
    return ["| " + " | ".join(r) + " |" for r in [header, ["---"] * len(header), *rows]]


def report(runs: Runs) -> str:
    check(runs)
    main: list[list[str]] = []
    places, fixed, sizes, ends = [], [], [], []
    for camera in CAMERAS:
        for labels in LABELS:
            mine = {k[2:]: r for k, r in runs.items() if k[:2] == (camera, labels)}
            name = [camera, labels]
            main.append(
                [
                    *name,
                    spread(repeats(runs, camera, labels)),
                    spread(repeats(runs, camera, labels, budget="0.1")),
                    spread(repeats(runs, camera, labels, what="found_iou50")),
                ]
            )
            by_place = {
                budget: {
                    p: mean(found(mine[p, seed], budget) for seed in SEEDS)
                    for p in PLACES
                }
                for budget in ("1.0", "0.1")
            }
            for budget, row in by_place.items():
                places.append([*name, budget, *(f"{row[p]:.1f}" for p in PLACES)])
                kept = [r["scores"][budget]["tuning_level"] for r in mine.values()]
                how = {"budget": budget, "cut": "tuning_level"}
                nobody = sum(len(k["clips_nobody_found"]) for k in kept) / len(SEEDS)
                clips = sum(k["clips_with_people"] for k in kept) / len(SEEDS)
                fixed.append(
                    [
                        *name,
                        budget,
                        spread(repeats(runs, camera, labels, **how)),
                        f"{mean(k['false_alarms_per_picture'] for k in kept):.2f}",
                        f"{mean(k['false_alarms_per_minute'] for k in kept):.0f}",
                        f"{nobody:.1f} of {clips:.0f}",
                    ]
                )
            pooled = [
                r["scores"]["1.0"]["test_level"]["by_size"] for r in mine.values()
            ]
            cells = []
            for size in pooled[0]:
                people = sum(s[size]["people"] for s in pooled)
                hits = sum(s[size]["found"] for s in pooled)
                cells.append(f"{100 * hits / people:.1f}" if people else "nobody")
            sizes.append([*name, *cells])
            if labels == "few":
                first = by_place["1.0"]
                hardest = min(first, key=lambda p: first[p])
                ends.append(f"{camera}: hardest place {hardest}, {first[hardest]:.1f}")
        few, every = (repeats(runs, camera, n) for n in ("few", "every"))
        gap = mean(every) - mean(few)
        enough = gap >= MIN_GAP - 1e-9  # an exact 5 must not fail on rounding
        verdict = "there is a gap to close" if enough else "below the stop line"
        ends.append(f"{camera}: every label finds {gap:+.2f} per 100, {verdict}")
    start, alarms = ["Camera", "Labels"], "False alarms allowed per picture"
    parts = {
        "People found, mean of the places (lowest to highest repeat)": table(
            [
                *start,
                "1 false alarm per picture",
                "1 per 10 pictures",
                "1 per picture, counting only marks that fit at overlap 0.5",
            ],
            main,
        ),
        "People found at each place": table([*start, alarms, *PLACES], places),
        "At the alert level fixed on the tuning pictures": table(
            [
                *start,
                alarms,
                "People found",
                "False alarms per picture it gave",
                "Per minute",
                "Clips with nobody found, mean of the repeats",
            ],
            fixed,
        ),
        "People found by size, 1 false alarm per picture, all runs pooled": table(
            [
                *start,
                *next(iter(runs.values()))["scores"]["1.0"]["test_level"]["by_size"],
            ],
            sizes,
        ),
    }
    text = [f"{title}:\n\n" + "\n".join(rows) for title, rows in parts.items()]
    return "\n\n".join([*text, "\n".join(ends)])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path)
    parser.add_argument("--lists", type=Path, default=Path("data/manifests/few-labels"))
    args = parser.parse_args()
    runs: Runs = {}
    for path in sorted(args.runs.rglob("run.json")):
        key, run = load(path.parent, args.lists)
        if key in runs:
            raise SystemExit(f"{path} repeats {key}")
        runs[key] = run
    print("commits:", *sorted({r["commit"] for r in runs.values()}))
    print(report(runs))


if __name__ == "__main__":
    main()
