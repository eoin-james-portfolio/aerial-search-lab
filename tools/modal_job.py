"""Run `kaggle_job.py` on Modal, the default GPU service of this repo.

    modal run tools/modal_job.py --commit <sha> --plans milestone-05-trial \
        --camera thermal --fold 210417_MtErie --seeds 8,9

One seed is one job on one Tesla T4, two at most at the same time. Several plans,
separated by commas, run one after another in the same job. The job file is the
one at <commit>, changed only in the GPU number: Kaggle's machine has two GPUs,
this one has one. Results go to a private volume; a job already there is refused,
unless Modal itself restarted it after taking its machine back. `--suffix` gives a
job a new name, to run it again. `--study` is the end of the study runs' names after
the seed: their short commit, and a suffix if they had one.
"""

import json
import shutil
import subprocess
from pathlib import Path

import modal  # ty: ignore[import-not-found]  (a user-level tool, not a repo dependency)

EMPTY_JOB = 'JOB = {"commit": "", "folds": [], "seeds": [], "cap": 0, "plan": "", "cameras": []}'
GPU_NUMBER = '{"CUDA_VISIBLE_DEVICES": str(gpu)}'
CAP = 5400  # seconds after which a plan starts no new run
LIMIT = CAP + 17000  # when Modal ends the whole job: the cost ceiling. DINOv2 at 3,000
# steps took up to 16,134 seconds.

app = modal.App("aerial-search-lab-jobs")
image = (
    modal.Image.debian_slim(python_version="3.12").apt_install("git").pip_install("uv")
)
footage = modal.Volume.from_name("aerial-search-lab-wisard")
results = modal.Volume.from_name("aerial-search-lab-results", create_if_missing=True)


@app.function(
    image=image,
    gpu="T4",
    cpu=4,
    memory=16384,
    timeout=LIMIT,
    max_containers=2,
    single_use_containers=True,
    retries=0,
    volumes={"/kaggle/input": footage.read_only(), "/results": results},
)
def run_job(name: str, sources: dict[str, str], study: str = "") -> dict:
    """Run each plan's job file; stop at the first plan with a failed run."""
    out = Path("/results") / name
    # A restart keeps the part before the colon and gets a new part after it.
    started_by = out / "input_id.txt"
    me = str(modal.current_input_id()).split(":")[0]
    if out.exists() and not (started_by.exists() and started_by.read_text() == me):
        return {"name": name, "refused": "already on the results volume"}
    if study and not (Path("/results") / study / "study.json").exists():
        return {"name": name, "refused": f"no finished study run {study}"}
    out.mkdir(exist_ok=True)
    started_by.write_text(me)
    results.commit()
    done: dict = {"name": name}
    for plan, source in sources.items():
        working = Path("/kaggle/working")
        for old in (working, Path("/tmp/repo"), Path("/tmp/m")):
            shutil.rmtree(old, ignore_errors=True)
        working.mkdir(parents=True)
        Path("/tmp/job.py").write_text(source)
        job = subprocess.run(
            ["python", "/tmp/job.py"], text=True, capture_output=True, check=False
        )
        shutil.copytree(working, out / plan, dirs_exist_ok=True)
        (out / plan / "log.txt").write_text(job.stdout + job.stderr)
        results.commit()
        report = json.loads((out / plan / "report.json").read_text())
        runs = {key: value for key, value in report.items() if "-seed" in key}
        done[plan] = {"rc": job.returncode, "s": report.get("total_s"), "runs": runs}
        failed = [r for r in runs.values() if not isinstance(r, dict) or r["rc"]]
        if job.returncode or failed or not runs:
            break
    return done


@app.local_entrypoint()
def main(
    commit: str,
    plans: str,
    camera: str,
    fold: str,
    seeds: str,
    suffix: str = "",
    study: str = "",
) -> None:
    if len(commit) != 40:
        raise SystemExit("commit must be the full 40-character SHA")
    if ("-studied-" in plans) != bool(study):
        raise SystemExit("--study goes with a plan that starts from study runs")
    base = subprocess.run(
        ["git", "show", f"{commit}:tools/kaggle_job.py"],
        text=True,
        capture_output=True,
        check=True,
    ).stdout
    if base.count(EMPTY_JOB) != 1 or base.count(GPU_NUMBER) != 1:
        raise SystemExit(
            "kaggle_job.py at this commit does not hold the expected lines"
        )
    base = base.replace(GPU_NUMBER, '{"CUDA_VISIBLE_DEVICES": "0"}')
    calls = []
    for seed in seeds.split(","):
        sources = {}
        for plan in plans.split(","):
            job = {
                "commit": commit,
                "folds": [fold],
                "seeds": [int(seed)],
                "cap": CAP,
                "plan": plan,
                "cameras": [camera],
            }
            if study:
                job["study"] = study
            sources[plan] = base.replace(EMPTY_JOB, f"JOB = {job!r}")
        name = f"{camera}-{fold}-s{seed}-{commit[:7]}{suffix}"
        calls.append(
            (name, sources, f"study-{camera}-s{seed}-{study}" if study else "")
        )
    for outcome in run_job.starmap(calls, return_exceptions=True):
        print(outcome, flush=True)
