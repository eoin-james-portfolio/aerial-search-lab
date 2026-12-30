"""Start a private Kaggle GPU job that runs one of the comparisons in `kaggle_job.py`.

    uv run python tools/kaggle_push.py <commit> <name> --folds 210529_Carnation --seeds 7

Needs the `kaggle` command signed in, and the private dataset. One fold and one
seed is four runs, or two for `milestone-05-room-1pct` and `milestone-05-labels`;
`milestone-05-trial` is two per camera and `milestone-06-trial` three. `--cap` stops
new runs after that many seconds; `--dry-run` writes the job without starting it.
"""

import argparse
import json
import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DATASET = "wisard-labelled-subset"
ADDED = "aerial-search-lab-few-labels"  # the clips and lists the first one lacks
LONGEST_RUN = 2400  # seconds: a run begun at the cap must finish and be archived
LONGEST_DINOV2 = 20000  # the trial's slowest run took 16,134
LONGEST_JOB = 12 * 3600  # Kaggle's own limit
EMPTY_JOB = 'JOB = {"commit": "", "folds": [], "seeds": [], "cap": 0, "plan": "", "cameras": []}'


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("commit", help="full SHA of a commit on main")
    parser.add_argument("name", help="short name for this job")
    parser.add_argument("--folds", nargs="+", required=True)
    parser.add_argument("--seeds", nargs="+", type=int, required=True)
    parser.add_argument(
        "--plan",
        choices=(
            "milestone-04",
            "milestone-05-room",
            "milestone-05-room-1pct",
            "milestone-05-labels",
            "milestone-05-trial",
            "milestone-05-trial-small",
            "milestone-06-trial",
            "few-labels-longer",
            "few-labels-fewer",
            "few-labels-dinov2-300",
            "few-labels-dinov2-1000",
            "few-labels-dinov2-3000",
        ),
        default="milestone-04",
    )
    cameras = ["rgb", "thermal"]
    parser.add_argument("--cameras", nargs="+", choices=cameras, default=cameras)
    parser.add_argument("--cap", type=int, default=2700)
    parser.add_argument("--user", default="eoinmcjames")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if len(args.commit) != 40:
        parser.error("commit must be the full 40-character SHA")
    source = (REPO_ROOT / "tools/kaggle_job.py").read_text()
    if source.count(EMPTY_JOB) != 1:
        raise SystemExit("tools/kaggle_job.py no longer holds the empty JOB line")
    job = {
        "commit": args.commit,
        "folds": args.folds,
        "seeds": args.seeds,
        "cap": args.cap,
        "plan": args.plan,
        "cameras": args.cameras,
    }
    datasets = [DATASET]
    if args.plan.startswith("few-labels"):
        if "thermal" in args.cameras:
            parser.error("Kaggle lacks nine heat clips: use --cameras rgb")
        datasets.append(ADDED)
    title = f"aerial-search-lab-{args.name}"
    out = REPO_ROOT / "outputs/kaggle" / args.name
    out.mkdir(parents=True, exist_ok=True)
    (out / "job.py").write_text(source.replace(EMPTY_JOB, f"JOB = {job!r}"))
    metadata = {
        "id": f"{args.user}/{title}",
        "title": title,
        "code_file": "job.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": True,
        "enable_internet": True,
        "dataset_sources": [f"{args.user}/{name}" for name in datasets],
        "competition_sources": [],
        "kernel_sources": [],
    }
    (out / "kernel-metadata.json").write_text(json.dumps(metadata, indent=1))
    push = ["kaggle", "kernels", "push", "-p", str(out)]
    longest = LONGEST_DINOV2 if "dinov2" in args.plan else LONGEST_RUN
    if args.cap + longest > LONGEST_JOB:
        parser.error(f"--cap can be {LONGEST_JOB - longest} at most for this plan")
    push += ["--accelerator", "NvidiaTeslaT4", "-t", str(args.cap + longest)]
    print(" ".join(push))
    if args.dry_run:
        return
    done = subprocess.run(push, text=True, capture_output=True)
    said = done.stdout + done.stderr
    print(said)
    # The kaggle command exits 0 even when it refuses a job.
    if "successfully pushed" not in said or "not valid" in said:
        raise SystemExit("Kaggle did not start the job as asked; see above")


if __name__ == "__main__":
    main()
