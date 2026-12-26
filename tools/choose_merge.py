"""How hard to merge marks: milestone 5's first fix, chosen on tuning pictures.

    uv run python tools/choose_merge.py --camera rgb --runs <folder of few-label runs>

Each rule is applied to the marks a detector saved for its tuning pictures, and the alert
level is set again. A round leaves one check-up place out and has tuning pictures from the
other three, so the four rounds share pictures and are not independent. The table gives
people found per 100, as the mean of three draws. The rule was fixed before the first reading
(`milestones/few-labels/05-cut-the-false-alarms.md`): a merge is kept if it finds at least
2 more people per 100 at 1 false alarm per 10 pictures, gains in 3 of the 4 rounds, and
loses at most 1 at 1 false alarm per picture. Of those, the best at 1 per 10 is chosen,
and the best at 1 per picture if two are level.
No test picture has a part in it.
"""

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from statistics import mean, median, stdev

import compare_detectors
import numpy as np
from aerial_search.data.few_labels import load_lists
from aerial_search.evaluation.alert_level import alert_level, scores_at
from aerial_search.evaluation.detection import GroundTruth, Prediction
from aerial_search.evaluation.predictions import (
    complete_predictions,
    truths,
)
from compare_detectors import PLACES, TIE
from merge_rule import Rule, by_iou, by_smaller_box

STRICT, LOOSE = 0.1, 1.0  # false alarms per picture
GAIN, AHEAD, LOSS = 2.0, 3, 1.0
NOW = "as now: overlap 0.5"


def both(boxes, scores):
    return by_smaller_box(0.5)(*by_iou(0.1)(boxes, scores))


RULES: dict[str, Rule] = {
    NOW: lambda boxes, scores: (boxes, scores),  # merged so when they were saved
    "overlap 0.3": by_iou(0.3),
    "overlap 0.1": by_iou(0.1),
    "half of the smaller mark": by_smaller_box(0.5),
    "the last two together": both,
}

# People found per 100, by false alarms allowed, round and draw.
Found = dict[tuple[float, str, int], float]


def people_found(
    pictures: Sequence[GroundTruth], marks: Sequence[Prediction], rule: Rule
) -> dict[float, float]:
    merged = [
        Prediction(m.image_id, *rule(np.asarray(m.boxes), np.asarray(m.scores)))
        for m in marks
    ]
    found = {}
    for allowed in (STRICT, LOOSE):
        seen = scores_at(pictures, merged, alert_level(pictures, merged, allowed))
        found[allowed] = 100 * seen["found"] / seen["people"]
    return found


def read(folder: Path, camera: str, lists: Path) -> dict[str, Found]:
    """Each rule's score for every run; refused unless the runs are one detector."""
    runs = compare_detectors.read(folder, camera, lists)
    compare_detectors.one_detector(str(folder), runs)
    scores: dict[str, Found] = {name: {} for name in RULES}
    for path in sorted(folder.rglob("run.json")):
        run = json.loads(path.read_text())
        config, key = run["config"], (run["fold"], run["seed"])
        if (config["camera"], config.get("labels")) != (camera, "few"):
            continue
        records = load_lists(lists, camera, *key)["validation"]
        saved = path.parent / "validation_predictions.jsonl"
        marks = list(complete_predictions(saved, records).values())
        for name, rule in RULES.items():
            found = people_found(truths(records), marks, rule)
            scores[name] |= {(allowed, *key): n for allowed, n in found.items()}
    return scores


def average(found: Found, allowed: float, place: str | None = None) -> float:
    return mean(
        n for (a, p, _), n in found.items() if a == allowed and place in (None, p)
    )


def choose(scores: dict[str, Found]) -> str:
    """The best merge that meets the rule, or today's."""
    now = scores[NOW]
    kept = {}
    for name, found in scores.items():
        gain = average(found, STRICT) - average(now, STRICT)
        ahead = sum(
            average(found, STRICT, p) - average(now, STRICT, p) > TIE for p in PLACES
        )
        loss = average(now, LOOSE) - average(found, LOOSE)
        # An exact 2 or 1 must not fail on rounding.
        if gain >= GAIN - TIE and ahead >= AHEAD and loss <= LOSS + TIE:
            kept[name] = (round(gain, 6), -loss)
    return max(kept, key=lambda name: kept[name]) if kept else NOW


def report(scores: dict[str, Found]) -> str:
    rounds = [f"without {place}" for place in PLACES]
    lines = [f"| Rule | False alarms per picture | {' | '.join(rounds)} | Mean |"]
    lines.append("|" + "---|" * (len(PLACES) + 3))
    for allowed in (STRICT, LOOSE):
        for name, found in scores.items():
            cells = " | ".join(f"{average(found, allowed, p):.1f}" for p in PLACES)
            whole = average(found, allowed)
            lines.append(f"| {name} | {allowed:g} | {cells} | {whole:.1f} |")
    chosen = choose(scores)
    lines += ["", f"Chosen: {chosen}"]
    if chosen != NOW:
        old, new = scores[NOW], scores[chosen]
        gains = [new[k] - old[k] for k in old if k[0] == STRICT]
        lines.append(
            f"Gain per run at {STRICT:g}: mean {mean(gains):+.1f}, median "
            f"{median(gains):+.1f}, standard deviation {stdev(gains):.1f}, "
            f"above 0 in {sum(g > TIE for g in gains)} of {len(gains)}"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", choices=("rgb", "thermal"), required=True)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--lists", type=Path, default=Path("data/manifests/few-labels"))
    args = parser.parse_args()
    print(f"Camera: {args.camera}, tuning pictures\n")
    print(report(read(args.runs, args.camera, args.lists)))


if __name__ == "__main__":
    main()
