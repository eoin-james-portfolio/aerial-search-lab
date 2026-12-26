"""Milestone 4's small trial: does studying first find more people, or stop?

    uv run python tools/study_trial.py --camera rgb --steps 1000 \
        --before <milestone 3's trials> --after <trials that studied first>

Both folders hold DINOv2 trials of one length at the camera's hardest place and Baker,
draws 7, 8 and 9, read on the tuning pictures: people found per 100 at 1 false alarm per
picture. `--before` may hold milestone 3's other lengths; they are left out. The trial
passes if the mean is higher. With no real effect it passes about half the time, so a
pass is not evidence of a gain. The rule was fixed before any study run
(`milestones/few-labels/04-learn-from-unlabelled-footage.md`). Test pictures are never read.
"""

import argparse
import json
from pathlib import Path
from statistics import mean

from compare_detectors import NO_EFFECT, TIE
from dinov2_trial import PLACES, read
from training_length import LENGTHS

FAILED = {
    1: "no more people found: make the one change and try again",
    2: "stop line met: no gain at known places after the one change",
}

Row = dict[tuple[str, int], float]


def check(before: dict, after: dict) -> None:
    """Everything but the study is equal. The code may differ; it is printed."""
    old, new = (
        {k: v for k, v in s["recipe"].items() if k not in NO_EFFECT}
        | {"tiling": s["tiling"], "weights": s["weights"]}
        for s in (before, after)
    )
    if old != new:
        names = sorted(k for k in old | new if old.get(k) != new.get(k))
        raise SystemExit(f"only the study may differ, not {names}")


def report(before: Row, after: Row, attempt: int = 1) -> str:
    trials = sorted(before)
    head = ["DINOv2", *(f"{p}, draw {s}" for p, s in trials), "Mean"]
    lines = ["| " + " | ".join(r) + " |" for r in (head, ["---"] * len(head))]
    for name, row in (("as released", before), ("studied first", after)):
        cells = " | ".join(f"{row[t]:.1f}" for t in trials)
        lines.append(f"| {name} | {cells} | {mean(row.values()):.1f} |")
    gain = mean(after[t] - before[t] for t in trials)
    end = (
        f"{gain:+.2f} per 100: go on to the full score"
        if gain > TIE
        else FAILED[attempt]
    )
    return "\n".join([*lines, "", end])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", choices=tuple(PLACES), required=True)
    parser.add_argument("--steps", type=int, choices=LENGTHS, required=True)
    parser.add_argument("--before", type=Path, required=True)
    parser.add_argument("--after", type=Path, required=True)
    parser.add_argument("--attempt", type=int, choices=tuple(FAILED), default=1)
    parser.add_argument("--lists", type=Path, default=Path("data/manifests/few-labels"))
    args = parser.parse_args()
    before, old = read(args.before, args.camera, args.lists, dinov2=True)
    after, new = read(
        args.after,
        args.camera,
        args.lists,
        dinov2=True,
        lengths=(args.steps,),
        studied=True,
    )
    check(old, new)
    print(
        f"Camera: {args.camera}, {args.steps} steps, tuning pictures, attempt {args.attempt}"
    )
    print(f"Study settings: {json.dumps(new['studies'][7]['settings'])}")
    for draw, study in sorted(new["studies"].items()):
        print(
            f"Study {draw}: commit {study['commit']}, weights {study['weights_sha256']}"
        )
    print("The length and the attempt are typed, not checked: see milestone 3's Log.")
    if old["code"] != new["code"]:
        print("The two sides were made with different code.")
    print(f"\n{report(before[args.steps], after[args.steps], args.attempt)}")


if __name__ == "__main__":
    main()
