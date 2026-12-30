"""Peak GPU memory and time of real DINOv2 training steps, on a Modal T4 (#563).

    modal run tools/dinov2_memory.py

Random pictures with a full batch of tiles, so no footage is needed. Takes about four
minutes, a few cents. Each size is trained twice, to show that a repeat gives the same
weights, and half precision is compared with full. Run it before a long job whenever
the model or the training step changes.
"""

import subprocess
import sys
import tomllib
from pathlib import Path

import modal  # ty: ignore[import-not-found]  (a user-level tool, not a repo dependency)

PACKAGES = ("projects/finetuned-detector/src", "shared/aerial_search/src")
LIBRARIES = ("torch", "torchvision", "transformers")  # at the versions in uv.lock
SIZES = {"colour": (384, 672), "heat": (448, 560)}  # height and width of a tile
STEPS = 20

app = modal.App("aerial-search-lab-dinov2-memory")
image = modal.Image.debian_slim(python_version="3.12")
lock = Path(__file__).resolve().parent.parent / "uv.lock"
if lock.exists():  # on this machine; Modal's has only this file and the packages
    root = lock.parent
    locked = tomllib.loads(lock.read_text())["package"]
    versions = {p["name"]: p["version"] for p in locked if p["name"] in LIBRARIES}
    image = image.pip_install(
        *(f"{name}=={versions[name]}" for name in LIBRARIES),
        *("pillow", "pycocotools", "boto3", "gdown", "av"),
    ).env({"PYTHONPATH": ":".join(f"/repo/{package}" for package in PACKAGES)})
    for package in PACKAGES:
        image = image.add_local_dir(root / package, f"/repo/{package}")


def train(height: int, width: int):
    import time

    import torch
    from finetuned_detector.experiment import (
        BaselineRecipe,
        build_model,
        build_optimiser,
        total_loss,
        use_deterministic_gpu,
    )

    gpu = torch.device("cuda")
    use_deterministic_gpu(gpu)
    recipe = BaselineRecipe(
        arch="fasterrcnn_dinov2_small",
        optimiser="adamw",
        learning_rate=1e-4,
        backbone_learning_rate=1e-5,
    )
    torch.manual_seed(0)
    model = build_model(recipe.arch, pretrained=True).to(gpu).train()
    optimiser = build_optimiser(model, recipe)
    seconds = []
    for _ in range(STEPS):
        tiles = [torch.rand(3, height, width, device=gpu) for _ in range(8)]
        corners = [torch.rand(n % 3 * 2, 2, device=gpu) * 250 for n in range(8)]
        targets = [
            {
                "boxes": torch.cat([c, c + 25], 1),
                "labels": torch.ones(len(c), dtype=torch.int64, device=gpu),
            }
            for c in corners
        ]
        start = time.time()
        loss = total_loss(model, tiles, targets)
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()
        loss.item()  # waits for the GPU
        seconds.append(time.time() - start)
    # Predicting runs the backbone in half precision; its grids must hardly change.
    batch = torch.rand(2, 3, height // 56 * 56, width // 56 * 56, device=gpu)
    full = model.backbone(batch)
    with torch.no_grad():
        half = model.backbone(batch)
    off = max(float((half[k] - g).norm() / g.norm()) for k, g in full.items())
    weights = {name: w.cpu() for name, w in model.state_dict().items()}
    return weights, sum(seconds[-10:]) / 10, off


@app.function(image=image, gpu="T4", cpu=2, memory=8192, timeout=600, retries=0)
def measure(name: str) -> None:
    # Its own process: the repeatable settings are read when the GPU is first used.
    code = f"import sys; sys.path.insert(0, '/root'); import {Path(__file__).stem} as m"
    subprocess.run([sys.executable, "-c", f"{code}; m.report({name!r})"], check=True)


def report(name: str) -> None:
    import torch

    first, seconds, off = train(*SIZES[name])
    peak = torch.cuda.max_memory_allocated() / 2**30
    room = torch.cuda.get_device_properties(0).total_memory / 2**30
    second, _, _ = train(*SIZES[name])
    same = all(torch.equal(w, second[key]) for key, w in first.items())
    print(f"{name}: {peak:.1f} of {room:.1f} GiB, {seconds:.2f} s a step, {same=}")
    print(f"{name}: half precision moves the grids by {off:.2%}")
    if not same:
        raise SystemExit("a repeated run gave different weights")
    if not off < 0.02:  # also catches a NaN
        raise SystemExit("half precision changes the grids too much")


@app.local_entrypoint()
def main() -> None:
    for name in SIZES:
        measure.remote(name)
