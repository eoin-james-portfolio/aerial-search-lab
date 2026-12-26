"""Let DINOv2 study one camera's unlabelled pictures (few-labels milestone 4, #443).

    python tools/study_dinov2.py --camera rgb --wisard <root> --public <root> \
        --lists data/manifests/few-labels --output <folder>

Writes `dinov2/` (what the detector starts from: the last step's teacher), `log.jsonl`
and, last, `study.json`. A folder without `study.json` is an unfinished run. The seed
decides what is drawn; on a GPU two runs of one seed still differ slightly.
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
from finetuned_detector.study import Settings, Study, average_part
from finetuned_detector.study_cuts import Cuts, together
from study_pictures import study_pictures
from torch.utils.data import DataLoader, WeightedRandomSampler

MAX_SKIPPED = 20
FILLER_CUTS = 256  # large cuts that the first filler of hidden parts is averaged over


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


def learn(study: Study, batches: Any, device: str, log: Path) -> int:
    """Every step of the run; returns how many were skipped.

    A step whose gradient is not a number is skipped, which half precision needs a few
    times at the start. More than `MAX_SKIPPED` would pass for a study that taught
    nothing, so the run stops. A loss that is not a number stops it at once.
    """
    optimiser = torch.optim.AdamW(study.groups())
    scaler = torch.amp.GradScaler(device, enabled=device == "cuda")
    started, skipped = time.monotonic(), 0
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
        norms = [
            float(torch.nn.utils.clip_grad_norm_(group["params"], 3.0))
            for group in optimiser.param_groups
        ]
        if all(map(math.isfinite, norms)):
            scaler.step(optimiser)
            study.follow(step)
        else:
            skipped += 1
            if skipped > MAX_SKIPPED:
                raise ValueError(f"step {step}: {skipped} steps were skipped")
        scaler.update()
        if step % 20 == 0 or step == study.settings.steps - 1:
            row = {
                name: round(float(loss.detach()), 4) for name, loss in losses.items()
            }
            row |= {"step": step, "s": round(time.monotonic() - started, 1)}
            row |= {"skipped": skipped, "scale": scaler.get_scale()}
            with log.open("a") as file:
                file.write(json.dumps(row) + "\n")
    return skipped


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
    code = commit()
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
    vit = original()
    sample = [cuts[i][0][0] for i in dict.fromkeys(drawn[:FILLER_CUTS])]
    study = Study(vit, settings, average_part(vit, torch.stack(sample))).to(device)
    skipped = learn(study, batches, device, args.output / "log.jsonl")
    result = study.result().cpu()
    now = result.state_dict()
    if all(torch.equal(weight, now[name]) for name, weight in vit.state_dict().items()):
        raise ValueError("the study changed nothing")
    result.save_pretrained(args.output / "dinov2")
    weights = args.output / "dinov2/model.safetensors"
    record = {
        "camera": args.camera,
        "commit": code,
        "model": [MODEL, REVISION],
        "settings": asdict(settings),
        "batch": args.batch,
        "workers": args.workers,  # a different number draws different cuts
        "skipped_steps": skipped,
        "gpu_gb": round(torch.cuda.max_memory_allocated() / 1e9, 1)
        if device == "cuda"
        else None,
        "seed": args.seed,
        "pictures": Counter(p.source for p in pictures),
        "drawn": Counter(pictures[i].source for i in drawn),
        "different_pictures_drawn": len(set(drawn)),
        "weights_sha256": hashlib.sha256(weights.read_bytes()).hexdigest(),
    }
    (args.output / "study.json").write_text(json.dumps(record, indent=2) + "\n")


if __name__ == "__main__":
    main()
