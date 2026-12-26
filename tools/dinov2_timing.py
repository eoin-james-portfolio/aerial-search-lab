"""Time the kinds of DINOv2 training the few-labels plan needs (milestone 2).

    modal run tools/dinov2_timing.py                    # one Tesla T4, about 10 minutes
    uv run python tools/dinov2_timing.py --laptop       # time to mark one picture

It measures cost only and trains nothing that is kept: the boxes are made up. The
model is the smallest DINOv2 (22M weights, Apache 2.0).

- **Detector:** DINOv2 as the backbone of a Faster R-CNN, every weight trained, on
  tiles of the small detector's size, 8 a step. Several picture sizes are made from
  its one grid of patches, as in ViTDet (https://arxiv.org/abs/2203.16527).
- **Unlabelled footage:** DINOv2's own training (https://arxiv.org/abs/2304.07193).
  A student sees two large crops, one partly hidden, and eight small ones, and learns
  to match a slowly moving average of itself. Crops come from real unlabelled
  pictures, so the time to read them is included.
"""

import argparse
import json
import random
import time
from pathlib import Path

try:
    from torch.utils.data import Dataset
except ImportError:  # `modal run` starts without torch
    Dataset = object
try:
    import modal  # ty: ignore[import-not-found]  (a user-level tool)
except ImportError:
    modal = None

MODEL = "facebook/dinov2-small"
REVISION = "ed25f3a31f01632728cabb09d1542f84ab7b0056"
PATCH, WIDTH = 14, 384
# The small detector's tiles; colour's 384 high is padded to whole patches.
TILES = {"rgb": (392, 672), "thermal": (448, 560)}
PROTOTYPES = 65536  # as in the released recipe


def backbone(source: str = MODEL):
    from transformers import Dinov2Model

    revision = REVISION if source == MODEL else "main"
    return Dinov2Model.from_pretrained(source, revision=revision)


def detector(source: str, camera: str):
    """Faster R-CNN on DINOv2, one person class."""
    import torch
    from torch import nn
    from torchvision.models.detection import FasterRCNN
    from torchvision.models.detection.anchor_utils import AnchorGenerator

    class Pyramid(nn.Module):
        out_channels = 256

        def __init__(self):
            super().__init__()
            self.vit = backbone(source)
            up = [nn.ConvTranspose2d(WIDTH, WIDTH, 2, 2) for _ in range(3)]
            self.scales = nn.ModuleList(
                [
                    nn.Sequential(up[0], nn.GELU(), up[1]),
                    up[2],
                    nn.Identity(),
                    nn.MaxPool2d(2),
                ]
            )
            self.out = nn.ModuleList(
                nn.Sequential(
                    nn.Conv2d(WIDTH, 256, 1), nn.Conv2d(256, 256, 3, padding=1)
                )
                for _ in range(4)
            )

        def forward(self, x):
            rows, columns = x.shape[-2] // PATCH, x.shape[-1] // PATCH
            patches = self.vit(pixel_values=x).last_hidden_state[:, 1:]
            grid = patches.transpose(1, 2).reshape(len(x), WIDTH, rows, columns)
            return {
                str(i): out(scale(grid))
                for i, (scale, out) in enumerate(
                    zip(self.scales, self.out, strict=True)
                )
            }

    height, width = TILES[camera]
    model = FasterRCNN(
        Pyramid(),
        num_classes=2,
        rpn_anchor_generator=AnchorGenerator(
            ((8,), (16,), (32,), (64,)), ((0.5, 1.0, 2.0),) * 4
        ),
        min_size=height,
        max_size=width,
        size_divisible=PATCH,
    )
    assert isinstance(model, torch.nn.Module)
    return model


def paced(step, steps: int, skip: int) -> dict:
    """Seconds a step, leaving out the first `skip`, and the most GPU memory used."""
    import torch

    torch.cuda.reset_peak_memory_stats()
    started = 0.0
    for number in range(steps + skip):
        if number == skip:
            torch.cuda.synchronize()
            started = time.monotonic()
        step(number)
    torch.cuda.synchronize()
    return {
        "s_per_step": round((time.monotonic() - started) / steps, 3),
        "gpu_gb": round(torch.cuda.max_memory_allocated() / 1e9, 1),
    }


def time_detector(camera: str, batch: int = 8, steps: int = 40) -> dict:
    import torch

    model = detector(MODEL, camera).cuda().train()
    optimiser = torch.optim.AdamW(model.parameters(), lr=1e-5)
    scaler = torch.amp.GradScaler()
    images = list(torch.rand(batch, 3, *TILES[camera], device="cuda"))
    box = torch.tensor([[100.0, 100, 130, 160], [300, 200, 320, 240]], device="cuda")
    label = torch.ones(2, dtype=torch.int64, device="cuda")
    targets = [{"boxes": box, "labels": label} for _ in images]

    def step(_: int) -> None:
        with torch.autocast("cuda", torch.float16):
            loss = sum(model(images, targets).values())
        optimiser.zero_grad()
        scaler.scale(loss).backward()
        scaler.step(optimiser)
        scaler.update()

    return paced(step, steps, 5)


class Crops(Dataset):
    """Two large crops and eight small ones of one random part of a real picture."""

    def __init__(self, pictures: list[Path]):
        self.pictures = pictures

    def __len__(self) -> int:
        return len(self.pictures)

    def __getitem__(self, index: int):
        from torchvision.io import ImageReadMode, decode_image
        from torchvision.transforms import v2

        image = decode_image(str(self.pictures[index]), mode=ImageReadMode.RGB)
        image = v2.RandomCrop(448, pad_if_needed=True)(image)
        colour = v2.RandomApply([v2.ColorJitter(0.4, 0.4, 0.2, 0.1)], 0.8)

        def cut(size: int, scale: tuple[float, float]):
            crop = v2.RandomResizedCrop(size, scale, antialias=True)
            view = v2.RandomHorizontalFlip()(crop(image))
            return v2.GaussianBlur(9, (0.1, 2.0))(colour(view)).float() / 255

        large = [cut(224, (0.32, 1.0)) for _ in range(2)]
        return large, [cut(98, (0.05, 0.32)) for _ in range(8)]


def time_unlabelled(
    folder: Path, batch: int, steps: int = 30, workers: int = 4
) -> dict:
    """One training step on unlabelled pictures, with and without reading them."""
    import copy

    import torch
    from torch import nn
    from torch.nn import functional as F

    def head() -> nn.Sequential:
        layers = (nn.Linear(WIDTH, 2048), nn.GELU(), nn.Linear(2048, 2048), nn.GELU())
        return nn.Sequential(*layers, nn.Linear(2048, 256))

    student = nn.ModuleDict({"vit": backbone(), "cls": head(), "patch": head()}).cuda()
    teacher = copy.deepcopy(student).requires_grad_(False).eval()
    last = nn.ModuleDict(
        {name: nn.Linear(256, PROTOTYPES, bias=False) for name in ("cls", "patch")}
    ).cuda()
    last_teacher = copy.deepcopy(last).requires_grad_(False)
    ours = [*student.parameters(), *last.parameters()]
    theirs = [*teacher.parameters(), *last_teacher.parameters()]
    optimiser = torch.optim.AdamW(ours, lr=1e-5)
    scaler = torch.amp.GradScaler()

    def logits(model, final, name: str, x):
        return final[name](F.normalize(model[name](x), dim=-1, eps=1e-6))

    def match(ours, theirs):
        return -(theirs * F.log_softmax(ours.float() / 0.1, -1)).sum(-1).mean()

    def learn(large, small) -> None:
        n = len(large) // 2
        hidden = torch.zeros(len(large), 256, dtype=torch.bool, device="cuda")
        for row in hidden[::2]:  # half of the large crops, about a third hidden
            row[torch.randperm(256, device="cuda")[:77]] = True
        with torch.autocast("cuda", torch.float16):
            with torch.no_grad():
                seen = teacher["vit"](pixel_values=large).last_hidden_state
                goal = logits(teacher, last_teacher, "cls", seen[:, 0])
                goal = (goal.float() / 0.05).softmax(-1)
                parts = logits(teacher, last_teacher, "patch", seen[:, 1:][hidden])
                parts = (parts.float() / 0.05).softmax(-1)
            view = student["vit"](pixel_values=large, bool_masked_pos=hidden)
            view = view.last_hidden_state
            tiny = student["vit"](pixel_values=small).last_hidden_state[:, 0]
            whole = logits(student, last, "cls", view[:, 0])
            local = logits(student, last, "cls", tiny)
            swapped = torch.cat([goal[n:], goal[:n]])
            loss = match(whole, swapped)
            for one in local.split(n):
                loss = loss + match(one, goal[:n]) + match(one, goal[n:])
            loss = loss + match(
                logits(student, last, "patch", view[:, 1:][hidden]), parts
            )
        optimiser.zero_grad()
        scaler.scale(loss).backward()
        scaler.unscale_(optimiser)
        nn.utils.clip_grad_norm_(ours, 3.0)
        scaler.step(optimiser)
        scaler.update()
        with torch.no_grad():
            for average, new in zip(theirs, ours, strict=True):
                average.lerp_(new, 0.004)

    def together(rows):
        large = torch.stack(
            [crop for k in range(2) for crop in (r[0][k] for r in rows)]
        )
        small = torch.stack(
            [crop for k in range(8) for crop in (r[1][k] for r in rows)]
        )
        return large, small

    pictures = sorted(folder.rglob("*.jpg"))
    random.Random(0).shuffle(pictures)
    needed = pictures * (1 + batch * (steps + 5) // len(pictures))
    loader = torch.utils.data.DataLoader(
        Crops(needed), batch, num_workers=workers, collate_fn=together, drop_last=True
    )
    held = [x.cuda() for x in next(iter(loader))]
    alone = paced(lambda _: learn(*held), steps, 5)
    batches = iter(loader)
    reading = paced(lambda _: learn(*(x.cuda() for x in next(batches))), steps, 5)
    return {**alone, "s_per_step_with_reading": reading["s_per_step"], "batch": batch}


def time_laptop(source: str) -> dict:
    """Seconds to mark one whole picture on the processor, tiles cut as in training."""
    import torch
    from aerial_search.data.tiling import tile_grid
    from finetuned_detector.experiment import BaselineRecipe, tile_spec

    result = {}
    for camera, zoom, size in (("rgb", 1, (3840, 2160)), ("thermal", 2, (640, 512))):
        spec = tile_spec(camera, BaselineRecipe(input="tiled", tile_zoom=zoom))
        assert spec is not None
        tiles = len(tile_grid(*size, spec.size, spec.overlap))
        model = detector(source, camera).eval()
        images = list(torch.rand(4, 3, *TILES[camera]))
        with torch.no_grad():
            model(images)
            started = time.monotonic()
            for _ in range(3):
                model(images)
        each = (time.monotonic() - started) / 12
        result[camera] = {
            "tiles": tiles,
            "s_per_tile": round(each, 3),
            "s_per_picture": round(each * tiles, 1),
        }
    result["weights_m"] = round(sum(p.numel() for p in model.parameters()) / 1e6, 1)
    return result


if modal is not None:
    app = modal.App("aerial-search-lab-dinov2-timing")
    image = modal.Image.debian_slim(python_version="3.12").pip_install(
        "torch==2.13.0", "torchvision==0.28.0", "transformers==5.18.0"
    )
    footage = modal.Volume.from_name("aerial-search-lab-wisard")

    @app.function(
        image=image,
        gpu="T4",
        cpu=4,
        memory=16384,
        timeout=1500,
        volumes={"/footage": footage.read_only()},
    )
    def on_gpu() -> dict:
        import tarfile

        clips = Path("/tmp/clips")
        # Hannegan is a study place: its pictures may be learned from without labels.
        names = {
            "rgb": "210812_Hannegan_Enterprise_VIS_0053",
            "thermal": "210812_Hannegan_Enterprise_IR_0054",
        }
        result: dict = {}
        for camera, name in names.items():
            with tarfile.open(f"/footage/{name}.tar") as tar:
                tar.extractall(clips / camera, filter="data")
            result[f"detector {camera}"] = time_detector(camera)
            print(result, flush=True)
            result[f"unlabelled {camera}"] = time_unlabelled(clips / camera, batch=32)
            print(result, flush=True)
        return result

    @app.local_entrypoint()
    def main() -> None:
        print(json.dumps(on_gpu.remote(), indent=1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--laptop", action="store_true", required=True)
    parser.add_argument("--model", default=MODEL, help="or a folder that holds it")
    print(json.dumps(time_laptop(parser.parse_args().model), indent=1))
