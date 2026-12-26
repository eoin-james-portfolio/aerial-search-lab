"""Run `study_dinov2.py` on Modal: one Tesla T4 for each study run (milestone 4, #443).

    modal run tools/study_job.py --commit <sha> --camera rgb --seeds 7,8,9
    modal run tools/study_job.py --commit <sha> --camera rgb --seeds 7 --timing

A study run goes to the private results volume, in `study-<camera>-s<seed>-<commit>`; one
that is already there is refused. `--timing` runs 60 steps, keeps no model and prints the
time. The clips of the study places are checked against the pinned footage before any
training. An unfinished run has no `study.json`: run it again with a new `--suffix`.
"""

import json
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
    out = Path("/tmp/timing" if timing else f"/results/{name}")
    if out.exists():
        return {"name": name, "refused": "already on the results volume"}
    repo, clips = Path("/tmp/repo"), Path("/tmp/wisard")
    clips.mkdir()

    def run(*words: str) -> None:
        subprocess.run(words, cwd=repo if repo.exists() else "/tmp", check=True)

    run("git", "clone", "-q", URL, str(repo))
    run("git", "checkout", "-q", commit)
    run("git", "merge-base", "--is-ancestor", commit, "origin/main")
    run("uv", "sync", "-q", "--frozen")
    started = time.monotonic()
    run("tar", "-xf", "/footage/manifests-few-labels.tar", "-C", "/tmp")
    lists = Path("/tmp/manifests/few-labels")
    with (lists / camera / "unlabelled.jsonl").open() as rows:
        needed = {json.loads(row)["collection_id"] for row in rows}
    for clip in sorted(needed):  # only study places are unpacked
        places = [Path("/public/wisard-study"), Path("/footage")]
        (tar, *_) = [p / f"{clip}.tar" for p in places if (p / f"{clip}.tar").exists()]
        run("tar", "-xf", str(tar), "-C", str(clips))
        run("uv", "run", "aerial-search", "check-data", str(clips), "--directory", clip)
    ready = round(time.monotonic() - started)
    kind = "timing" if timing else "study"
    steps = STEPS[kind]
    words = ["--camera", camera, "--seed", str(seed), "--steps", str(steps)]
    words += ["--head-steps", str(steps // 10)]
    words += ["--wisard", str(clips), "--public", "/public", "--lists", str(lists)]
    run("uv", "run", "python", "tools/study_dinov2.py", *words, "--output", str(out))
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
