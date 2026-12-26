"""Run `study_dinov2.py` on Modal: one Tesla T4 for each study run (milestone 4, #443).

    modal run --detach tools/study_job.py --commit <sha> --camera rgb --seeds 7,8,9
    modal run --detach tools/study_job.py --commit <sha> --camera rgb --seeds 7 --timing

A finished study run goes to the private results volume, in
`study-<camera>-s<seed>-<commit>`; one that is already there is refused. A run that Modal
restarts begins again. One that fails or runs out of time leaves only its log, under a
name that ends in `-failed-<time>`, so the same command can be used again. `--timing`
runs 60 steps, keeps only its log and prints the time. Read every printed line: one
failed run does not stop the others. The clips of the study places are checked against the
pinned footage before any training.
"""

import json
import shutil
import subprocess
import time
from pathlib import Path

import modal  # ty: ignore[import-not-found]  (a user-level tool, not a repo dependency)

URL = "https://github.com/eoin-james-portfolio/aerial-search-lab"
LIMIT = 4500  # seconds after which Modal ends the job: at most about $1.10
STEPS = {"timing": 60, "study": 2000}  # the study's: the milestone file's settings

app = modal.App("aerial-search-lab-study")
image = (
    modal.Image.debian_slim(python_version="3.12").apt_install("git").pip_install("uv")
)
footage = modal.Volume.from_name("aerial-search-lab-wisard")
public = modal.Volume.from_name("aerial-search-lab-public")
results = modal.Volume.from_name("aerial-search-lab-results")


@app.function(
    image=image,
    gpu="T4",
    cpu=4,
    memory=16384,
    timeout=LIMIT,
    max_containers=2,
    single_use_containers=True,
    retries=0,
    volumes={
        "/footage": footage.read_only(),
        "/public": public.read_only(),
        "/results": results,
    },
)
def study(commit: str, camera: str, seed: int, name: str, timing: bool) -> dict:
    begun = time.monotonic()
    if timing:
        name += f"-timing-{int(time.time())}"
    out, kept = Path("/tmp/study"), Path("/results") / name
    if kept.exists():
        return {"name": name, "refused": "already on the results volume"}
    repo, clips = Path("/tmp/repo"), Path("/tmp/wisard")
    clips.mkdir()

    def run(*words: str) -> None:
        subprocess.run(words, cwd=repo if repo.exists() else "/tmp", check=True)

    run("git", "clone", "-q", URL, str(repo))
    run("git", "checkout", "-q", commit)
    run("git", "merge-base", "--is-ancestor", commit, "origin/main")
    run("uv", "sync", "-q", "--frozen")
    check = "import torch, sys; sys.exit(not torch.cuda.is_available())"
    run("uv", "run", "python", "-c", check)  # not a slow run on the processor
    started = time.monotonic()
    run("tar", "-xf", "/footage/manifests-few-labels.tar", "-C", "/tmp")
    lists = Path("/tmp/manifests/few-labels")
    with (lists / camera / "unlabelled.jsonl").open() as rows:
        needed = {json.loads(row)["collection_id"] for row in rows}
    places = [Path("/public/wisard-study"), Path("/footage")]
    tars = {}
    for clip in sorted(needed):  # only study places are unpacked
        found = [p / f"{clip}.tar" for p in places if (p / f"{clip}.tar").exists()]
        if not found:
            raise FileNotFoundError(f"{clip}.tar is on neither volume")
        tars[clip] = found[0]
    for clip, tar in tars.items():
        run("tar", "-xf", str(tar), "-C", str(clips))
        run("uv", "run", "aerial-search", "check-data", str(clips), "--directory", clip)
    ready = round(time.monotonic() - started)
    kind = "timing" if timing else "study"
    steps = STEPS[kind]
    words = ["--camera", camera, "--seed", str(seed), "--steps", str(steps)]
    words += ["--head-steps", str(steps // 10)]
    words += ["--wisard", str(clips), "--public", "/public", "--lists", str(lists)]
    words += ["--output", str(out)]
    # Ends before Modal's own limit, which would lose the log too.
    left = LIMIT - 120 - (time.monotonic() - begun)
    try:
        train = ["uv", "run", "python", "tools/study_dinov2.py", *words]
        subprocess.run(train, cwd=repo, check=True, timeout=left)
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
        if (out / "log.jsonl").exists():
            failed = Path("/results") / f"{name}-failed-{int(time.time())}"
            failed.mkdir()
            shutil.copy(out / "log.jsonl", failed)
            results.commit()
        raise
    # The name appears only once everything is there.
    partial = Path("/results") / f"{name}-partial"
    leave = shutil.ignore_patterns("dinov2", "study.json") if timing else None
    shutil.copytree(out, partial, ignore=leave, dirs_exist_ok=True)
    partial.rename(kept)
    results.commit()
    last = json.loads((out / "log.jsonl").read_text().splitlines()[-1])
    record = json.loads((out / "study.json").read_text())
    return {"name": name, "unpacked_s": ready, "last": last, "study": record}


@app.local_entrypoint()
def main(
    commit: str, camera: str, seeds: str, timing: bool = False, suffix: str = ""
) -> None:
    if len(commit) != 40:
        raise SystemExit("commit must be the full 40-character SHA")
    calls = [
        (commit, camera, int(s), f"study-{camera}-s{s}-{commit[:7]}{suffix}", timing)
        for s in seeds.split(",")
    ]
    for outcome in study.starmap(calls, return_exceptions=True):
        print(outcome, flush=True)
