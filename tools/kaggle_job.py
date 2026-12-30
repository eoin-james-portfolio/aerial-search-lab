"""A comparison from PLANS, run inside a private Kaggle job.

`tools/kaggle_push.py` fills in JOB and starts it; it does not run on a laptop.
Two T4s, one run at a time on each: RGB on one and thermal on the other, or, for
one camera, half of the places on each. Only
scores and predictions leave the job, never footage.
"""

import gzip
import json
import os
import shutil
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

JOB = {"commit": "", "folds": [], "seeds": [], "cap": 0, "plan": "", "cameras": []}
COMMIT, FOLDS, SEEDS, CAP = JOB["commit"], JOB["folds"], JOB["seeds"], JOB["cap"]
T0 = time.time()
W, REPO = Path("/kaggle/working"), Path("/tmp/repo")
report: dict[str, Any] = {"commit": COMMIT, "folds": FOLDS, "seeds": SEEDS}
lock = threading.Lock()


def sh(name, cmd, cwd=None, env=None):
    t = time.time()
    r = subprocess.run(
        cmd,
        shell=True,
        text=True,
        capture_output=True,
        cwd=cwd,
        env={**os.environ, **(env or {})},
    )
    with lock:
        report[name] = {
            "rc": r.returncode,
            "s": round(time.time() - t, 1),
            "end": round(time.time() - T0),
            "err": r.stderr[-1500:] if r.returncode else "",
            **({"out": r.stdout} if name == "limits" else {}),
        }
        print(name, json.dumps(report[name]), flush=True)
        (W / "report.json").write_text(json.dumps(report, indent=1))
    return r.returncode


SETUP = (
    "pip install -q uv"
    " && git clone -q https://github.com/eoin-james-portfolio/aerial-search-lab /tmp/repo"
    f" && cd /tmp/repo && git checkout -q {COMMIT}"
    " && uv sync --frozen --no-dev --all-packages --python 3.12 -q"
)
assert sh("setup", SETUP) == 0
with gzip.open(
    REPO / "shared/aerial_search/src/aerial_search/data/checksums/wisard-full.tsv.gz",
    "rt",
) as f:
    names = {line.split("/")[0] for line in f}
raw = REPO / "data/raw/wisard-full"
raw.mkdir(parents=True)
manifests, few_labels, copies, tars = None, None, [], []
for root, _dirs, files in os.walk("/kaggle/input"):
    here = Path(root)
    if (
        here.name in names
        and any(x.endswith((".jpg", ".jpeg")) for x in files)
        and not (raw / here.name).exists()
    ):
        (raw / here.name).mkdir()
        copies += [(here / x, raw / here.name / x) for x in files]
    if "all_pairs.jsonl" in files:
        manifests = here
    if here.name == "few-labels" and not files:
        few_labels = here
    tars += [here / x for x in files if x.endswith(".tar")]
# A local copy: every normal run hashes all the footage, and the mounted dataset is slow to read.
t = time.time()
with ThreadPoolExecutor(32) as pool:
    list(pool.map(lambda c: shutil.copyfile(*c), copies))
for x in tars:
    target = raw if x.stem in names else Path("/tmp/m")
    target.mkdir(exist_ok=True)
    subprocess.run(["tar", "-xf", str(x), "-C", str(target)], check=True)
manifests = manifests or Path("/tmp/m/manifests/wisard-full")
(REPO / "data/manifests").mkdir(parents=True)
shutil.copytree(manifests, REPO / "data/manifests/wisard-full")
few_labels = few_labels or Path("/tmp/m/manifests/few-labels")
if few_labels.exists():  # training refuses lists that differ from the pinned ones
    shutil.copytree(few_labels, REPO / "data/manifests/few-labels")
if JOB["plan"].startswith("few-labels"):  # stop before any paid training
    lists = [
        x
        for camera in JOB["cameras"]
        for fold in FOLDS
        for x in (REPO / "data/manifests/few-labels" / camera / fold).glob("*.jsonl")
    ]
    listed = {json.loads(line)["image"] for x in lists for line in x.open()}
    missing = sorted(x for x in listed if not (raw / x).exists())
    if missing or not listed:
        raise SystemExit(
            f"{len(missing)} of {len(listed)} pictures missing: {missing[:3]}"
        )
report["copy"] = {"files": len(copies), "s": round(time.time() - t, 1)}
sh("limits", "ulimit -Hn; ulimit -n $(ulimit -Hn); df -h /dev/shm")
print("copy", report["copy"], flush=True)

# Each arm's name ends the run name; the flags are what differs between arms.
TILED = {"rgb": "--input tiled", "thermal": "--input tiled --tile-zoom 2"}
PLANS = {
    "milestone-04": {
        "rgb": {
            "10pct-cache": "--percent 10 --input cache",
            "10pct-tiled": f"--percent 10 {TILED['rgb']}",
        },
        "thermal": {
            "10pct-cache": "--percent 10 --input cache",
            "10pct-tiled-x2": f"--percent 10 {TILED['thermal']}",
        },
    },
    # Milestone 05, step 1: arms B and D, labels only, 600 steps.
    "milestone-05-room": {
        camera: {
            f"{percent}pct-600steps": f"--percent {percent} {flags} --steps 600"
            for percent in (10, 100)
        }
        for camera, flags in TILED.items()
    },
    # The same check at 1% of labels; arm D's 100% runs are reused.
    "milestone-05-room-1pct": {
        camera: {"1pct-600steps": f"--percent 1 {flags} --steps 600"}
        for camera, flags in TILED.items()
    },
    # Step 2: arm A at 1%, also boxing the unlabelled training frames.
    "milestone-05-labels": {
        camera: {
            "1pct-300steps-labels": f"--percent 1 {flags} --steps 300 --label-unlabelled"
        }
        for camera, flags in TILED.items()
    },
    # Step 3, the trial: the labeller, then arm C on the boxes it drew, in the
    # same job. Arm B is step 1b's.
    "milestone-05-trial": {
        camera: {
            "labeller": f"--percent 1 {flags} --steps 300 --label-unlabelled",
            "arm-c": f"--percent 1 {flags} --steps 600 --batch-size 8"
            " --labels-from {labeller}",
        }
        for camera, flags in TILED.items()
    },
    # The one change the Harm line allows, for RGB: small regions without a
    # self-made box are left out of the loss.
    "milestone-05-trial-small": {
        "rgb": {
            "labeller": f"--percent 1 {TILED['rgb']} --steps 300 --label-unlabelled",
            "arm-c": f"--percent 1 {TILED['rgb']} --steps 600 --batch-size 8"
            " --labels-from {labeller} --small-unknown",
        },
    },
    # Milestone 06, step 3: milestone 05's arm B again, now saving its boxes on the
    # labelled frames, then both arms of the second look on its boxes.
    "milestone-06-trial": {
        camera: {
            "detector": f"--percent 10 {flags} --steps 600 --box-labelled",
            "frozen": "second-look frozen --detector-run {detector}",
            "lora": "second-look lora --detector-run {detector}",
        }
        for camera, flags in TILED.items()
    },
}
# Few-labels milestone 2, choosing the training length (#441). Compared on the tuning
# pictures only, so the test pass is cut to 20 pictures, which makes them scratch runs.
LENGTHS = {300: 100, 1000: 200, 3000: 500}  # steps: how often the tuning is scored
for labels in ("few", "every"):
    PLANS[f"few-labels-length-{labels}"] = {
        camera: {
            f"{labels}-{steps}steps": f"--labels {labels} {flags} --steps {steps}"
            f" --eval-every {every} --scratch --limit-test-frames 20"
            for steps, every in LENGTHS.items()
        }
        for camera, flags in TILED.items()
    }
# Milestone 2's main runs, at the lengths the trials picked. Both amounts of labels run
# in one job: 24 jobs make the 48 runs.
CHOSEN = {
    "rgb": {"few": 300, "every": 1000},
    "thermal": {"few": 1000, "every": 300},
}
PLANS["few-labels-main"] = {
    camera: {
        labels: f"--labels {labels} {TILED[camera]} --steps {steps}"
        f" --eval-every {LENGTHS[steps]}"
        for labels, steps in lengths.items()
    }
    for camera, lengths in CHOSEN.items()
}
# The check before a camera with a small gap is dropped: every label, trained longer.
PLANS["few-labels-longer"] = {
    camera: {
        "every": f"--labels every {flags} --steps 3000 --eval-every {LENGTHS[3000]}"
    }
    for camera, flags in TILED.items()
}
# Milestone 3 (#442): DINOv2 with few labels, at the simple detector's three lengths. The
# rates come from published practice (milestones/few-labels/03-swap-in-dinov2.md).
DINOV2 = (
    "--arch fasterrcnn_dinov2_small --optimiser adamw"
    " --learning-rate 1e-4 --backbone-learning-rate 1e-5"
)
# One plan for each length: a job saves its results at the end of each plan.
for steps, every in LENGTHS.items():
    PLANS[f"few-labels-dinov2-{steps}"] = {
        camera: {
            "dinov2": f"--labels few {flags} {DINOV2} --steps {steps}"
            f" --eval-every {every} --scratch --limit-test-frames 20"
        }
        for camera, flags in TILED.items()
    }
# Milestone 4 (#443): the same, started from the study run of the same camera and draw.
STUDY = "/results/study-{camera}-s{seed}-{study}"  # as `study_job.py` names it
for steps in LENGTHS:
    PLANS[f"few-labels-studied-{steps}"] = {
        camera: {"studied": f"{runs['dinov2']} --studied {STUDY}"}
        for camera, runs in PLANS[f"few-labels-dinov2-{steps}"].items()
    }
# Milestone 2's stop line asks for smaller few-label sets once: half of each draw, at the
# length chosen for the whole draw.
PLANS["few-labels-fewer"] = {
    camera: {"fewer": PLANS["few-labels-main"][camera]["few"].replace("few", "fewer")}
    for camera in TILED
}
PLAN = JOB["plan"]
# Reading 4K pictures held the GPU up. The number of readers does not change a result.
FOUR = (
    "few-labels-main",
    "few-labels-longer",
    "few-labels-fewer",
    "few-labels-dinov2-",
    "few-labels-studied-",
)
WORKERS = 4 if PLAN.startswith(FOUR) else 2


def save(label):
    """Archive one run as soon as it ends: a job stopped at its time limit keeps these."""
    # A scratch run's directory starts with "scratch-".
    for plan in (PLAN, f"scratch-{PLAN}"):
        if (REPO / "outputs" / plan / label).exists():
            part = Path("/tmp") / f"{label}.tar.gz"
            command = ["tar", "-czf", str(part), "--exclude=checkpoints"]
            command += ["-C", str(REPO / "outputs"), f"{plan}/{label}"]
            try:
                subprocess.run(command, check=True)
                shutil.move(part, W / part.name)
            except (OSError, subprocess.CalledProcessError) as error:
                # The next runs still start. `sh` writes the report after each.
                with lock:
                    report[f"{label} not saved"] = str(error)


def camera_runs(gpu, camera, folds):
    """One camera's runs at these places on one GPU, one at a time."""
    for seed in SEEDS:
        for fold in folds:
            # A later arm reads the first one's run directory of this fold and seed.
            earlier = {
                arm: REPO / "outputs" / PLAN / f"{camera}-{fold}-{arm}-seed{seed}"
                for arm in ("labeller", "detector")
            }
            study = {"camera": camera, "seed": seed, "study": JOB.get("study")}
            for arm, flags in PLANS[PLAN].get(camera, {}).items():
                label = f"{camera}-{fold}-{arm}-seed{seed}"
                if time.time() - T0 > CAP:
                    with lock:
                        report[label] = "skipped: time cap"
                    continue
                if not flags.startswith("second-look"):
                    flags = f"train-baseline {camera} --fold {fold} {flags}"
                command = (  # each 4K picture read ahead holds 72 files open
                    "ulimit -n $(ulimit -Hn) && "
                    f"/tmp/repo/.venv/bin/aerial-search {flags.format(**earlier, **study)}"
                    f" --device cuda --seed {seed}"
                    f" --workers {WORKERS} --run-name {PLAN}/{label}"
                )
                sh(label, command, REPO, {"CUDA_VISIBLE_DEVICES": str(gpu)})
                save(label)


# A job's time is charged once however many of its GPUs work, so neither stands idle.
if len(JOB["cameras"]) == 1:
    lanes = [(JOB["cameras"][0], FOLDS[gpu::2]) for gpu in range(2)]
else:
    lanes = [(camera, FOLDS) for camera in ("rgb", "thermal")]
threads = [
    threading.Thread(target=camera_runs, args=(gpu, camera, folds))
    for gpu, (camera, folds) in enumerate(lanes)
]
for x in threads:
    x.start()
for x in threads:
    x.join()
report["total_s"] = round(time.time() - T0)
(W / "report.json").write_text(json.dumps(report, indent=1))
