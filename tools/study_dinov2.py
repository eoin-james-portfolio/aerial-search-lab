"""Let DINOv2 study one camera's unlabelled pictures (few-labels milestone 4, #443).

    python tools/study_dinov2.py --camera rgb --wisard <root> --public <root> \
        --lists data/manifests/few-labels --output <folder>

Writes `dinov2/` (what the detector starts from: the last step's teacher), `log.jsonl`
and, last, `study.json`. A folder without `study.json` is an unfinished run.
"""

import argparse
import hashlib
import json
import math
import subprocess
import time
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch
from finetuned_detector.dinov2 import MODEL, REVISION
from finetuned_detector.study import Settings, Study
from finetuned_detector.study_cuts import Cuts, together
from study_pictures import study_pictures
from torch.utils.data import DataLoader, WeightedRandomSampler


def original() -> Any:
    from transformers import Dinov2Model

    loaded: Any = Dinov2Model.from_pretrained(
        MODEL, revision=REVISION, dtype=torch.float32, output_loading_info=True
    )
    vit, info = loaded
    if info["missing_keys"] or info["mismatched_keys"]:
        raise ValueError(f"{MODEL} did not fill every weight: {info}")
    return vit


def commit() -> str:
    def git(*words: str) -> str:
        done = subprocess.run(
            ["git", *words], text=True, capture_output=True, check=True
        )
        return done.stdout.strip()

    return git("rev-parse", "HEAD") + ("-dirty" if git("status", "--porcelain") else "")


def learn(study: Study, batches: Any, device: str, log: Path) -> None:
    """Every step of the run; stops at the first loss that is not a number."""
    optimiser = torch.optim.AdamW(study.groups())
    scaler = torch.amp.GradScaler(device, enabled=device == "cuda")
    started = time.monotonic()
    for step, (large, small) in enumerate(batches):
        study.set_rates(optimiser, step)
        large, small = large.to(device), small.to(device)
        with torch.autocast(device, torch.float16, enabled=device == "cuda"):
            losses = study.losses(large, small, step)
            total = study.total(losses)
        value = float(total.detach())
        if not math.isfinite(value):
            raise ValueError(f"step {step}: the loss is {value}")
        optimiser.zero_grad()
        scaler.scale(total).backward()
        scaler.unscale_(optimiser)
        for group in optimiser.param_groups:
            torch.nn.utils.clip_grad_norm_(group["params"], 3.0)
        scaler.step(optimiser)
        scaler.update()
        study.follow(step)
        if step % 20 == 0 or step == study.settings.steps - 1:
            row = {
                name: round(float(loss.detach()), 4) for name, loss in losses.items()
            }
            row |= {"step": step, "s": round(time.monotonic() - started, 1)}
            with log.open("a") as file:
                file.write(json.dumps(row) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", choices=("rgb", "thermal"), required=True)
    for name in ("wisard", "public", "lists", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=Settings.steps)
    parser.add_argument("--head-steps", type=int, default=Settings.head_steps)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    args.output.mkdir(parents=True)  # never over an earlier run
    settings = Settings(steps=args.steps, head_steps=args.head_steps)
    pictures = study_pictures(
        args.camera, lists=args.lists, wisard=args.wisard, public=args.public
    )
    torch.manual_seed(args.seed)
    order = torch.Generator().manual_seed(args.seed)
    chances = [p.chance for p in pictures]
    drawn = list(
        WeightedRandomSampler(chances, args.steps * args.batch, generator=order)
    )
    cuts = Cuts([p.path for p in pictures], args.camera)
    batches = DataLoader(
        cuts,
        args.batch,
        sampler=drawn,
        num_workers=args.workers,
        collate_fn=together,
        generator=order,
    )
    device = "cuda" if torch.cuda.is_available() else "cpu"
    study = Study(original(), settings).to(device)
    learn(study, batches, device, args.output / "log.jsonl")
    study.result().cpu().save_pretrained(args.output / "dinov2")
    weights = args.output / "dinov2/model.safetensors"
    record = {
        "camera": args.camera,
        "commit": commit(),
        "model": [MODEL, REVISION],
        "settings": asdict(settings),
        "batch": args.batch,
        "seed": args.seed,
        "pictures": Counter(p.source for p in pictures),
        "drawn": Counter(pictures[i].source for i in drawn),
        "different_pictures_drawn": len(set(drawn)),
        "weights_sha256": hashlib.sha256(weights.read_bytes()).hexdigest(),
    }
    (args.output / "study.json").write_text(json.dumps(record, indent=2) + "\n")


if __name__ == "__main__":
    main()
