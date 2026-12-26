"""DINOv2 goes on learning from pictures without labels (few-labels milestone 4, #443).

A student sees two large cuts of a picture, some of them partly hidden, and eight small
ones. It learns to describe them as its teacher, a slowly moving average of itself,
describes the large ones. The losses are those of DINOv2 (https://arxiv.org/abs/2304.07193
and its released code), with two changes for a short run on few pictures:

- Only the last block is trained in full. The other blocks get small added layers (LoRA)
  on their queries and values, as in ExPLoRA (https://arxiv.org/abs/2406.10973).
- The similarities between the parts of a picture are held close to those of the original
  model, as in DINOv3 (https://arxiv.org/abs/2508.10104).

Hidden parts are filled with one learned vector. The released one is all zeros, which
spoils the parts that are not hidden too, so it starts as the average part instead.
"""

import copy
import math
from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.nn.utils import parametrizations


@dataclass(frozen=True)
class Settings:
    steps: int = 2000
    head_steps: int = 200  # at the start, only the new head learns
    rank: int = 8
    prototypes: int = 8192
    learning_rate: float = 1e-4
    head_learning_rate: float = 5e-4
    weight_decay: float = 0.04
    momentum: float = 0.994  # of the teacher, rising to 1
    spread: float = 0.1  # weight of KoLeo, which keeps descriptions apart
    hold: float = 2.0  # weight of the guard on the original's similarities
    hidden: tuple[float, float] = (0.1, 0.5)  # part of a large cut that is hidden


class Added(nn.Module):
    """A frozen linear layer plus a small trained one that starts at zero (LoRA)."""

    def __init__(self, base: nn.Linear, rank: int):
        super().__init__()
        self.base = base.requires_grad_(False)
        self.down = nn.Linear(base.in_features, rank, bias=False)
        self.up = nn.Linear(rank, base.out_features, bias=False)
        nn.init.zeros_(self.up.weight)

    def forward(self, x: Tensor) -> Tensor:
        return self.base(x) + self.up(self.down(x))

    def merged(self) -> nn.Linear:
        plain = copy.deepcopy(self.base)
        with torch.no_grad():
            plain.weight += self.up.weight @ self.down.weight
        return plain


def add_layers(vit: Any, rank: int) -> None:
    """Freeze DINOv2 except its last block and closing norm; add LoRA to the rest."""
    vit.requires_grad_(False)
    *early, last = vit.encoder.layer
    for block in early:
        for name in ("q_proj", "v_proj"):
            layer = getattr(block.attention, name)
            setattr(block.attention, name, Added(layer, rank))
    last.requires_grad_(True)
    vit.layernorm.requires_grad_(True)


def merge_layers(vit: Any) -> Any:
    """A copy with the added layers folded in: the shape DINOv2 came in."""
    plain = copy.deepcopy(vit)
    for block in plain.encoder.layer:
        for name in ("q_proj", "v_proj"):
            layer = getattr(block.attention, name)
            if isinstance(layer, Added):
                setattr(block.attention, name, layer.merged())
    return plain


class Head(nn.Module):
    """DINOv2's projection head. Its trained one was never released: this starts new."""

    def __init__(self, width: int, prototypes: int, hidden: int = 2048):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(width, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, 256),
        )
        for layer in self.mlp.children():
            if isinstance(layer, nn.Linear):
                nn.init.trunc_normal_(layer.weight, std=0.02)
                nn.init.zeros_(layer.bias)
        last = nn.Linear(256, prototypes, bias=False)
        self.last = parametrizations.weight_norm(last)
        with torch.no_grad():
            self.last.parametrizations.weight.original0.fill_(1)

    def forward(self, x: Tensor) -> Tensor:
        return self.last(F.normalize(self.mlp(x), dim=-1, eps=1e-6))


class Target(nn.Module):
    """The teacher's answers, sharpened, less their running average.

    Without the average every picture can end with the same answer.
    """

    centre: Tensor

    def __init__(self, prototypes: int):
        super().__init__()
        self.register_buffer("centre", torch.zeros(1, prototypes))

    @torch.no_grad()
    def forward(self, logits: Tensor, temperature: float) -> Tensor:
        logits = logits.float()
        answers = ((logits - self.centre) / temperature).softmax(-1)
        self.centre.lerp_(logits.mean(0, keepdim=True), 0.1)
        return answers


def mismatch(student: Tensor, answers: Tensor) -> Tensor:
    """Cross-entropy between the student's and the teacher's answers."""
    return -(answers * F.log_softmax(student.float() / 0.1, -1)).sum(-1).mean()


def crowding(features: Tensor) -> Tensor:
    """KoLeo: high when a picture's description is close to its nearest neighbour's."""
    with torch.autocast(features.device.type, enabled=False):
        x = F.normalize(features.float(), dim=-1, eps=1e-8)
        near = (x @ x.T).fill_diagonal_(-1).argmax(1)
        return -torch.log(F.pairwise_distance(x, x[near], eps=1e-8) + 1e-8).mean()


def drift(patches: Tensor, original: Tensor) -> Tensor:
    """How far the similarities between a picture's parts are from the original's."""

    def alike(x: Tensor) -> Tensor:
        x = F.normalize(x.float(), dim=-1)
        return (x @ x.transpose(1, 2)).clamp(min=0)

    with torch.autocast(patches.device.type, enabled=False):
        return F.mse_loss(alike(patches), alike(original))


def entropy(answers: Tensor) -> Tensor:
    return -(answers * torch.log(answers + 1e-12)).sum(-1).mean()


def hide(cuts: int, parts: int, share: tuple[float, float], device: Any) -> Tensor:
    """Which parts are hidden: a random share of one of each picture's two large cuts."""
    hidden = torch.zeros(cuts, parts, dtype=torch.bool, device=device)
    pictures = cuts // 2
    for picture in range(pictures):
        row = picture + pictures * (picture % 2)
        count = round(parts * float(torch.empty(1).uniform_(*share)))
        hidden[row, torch.randperm(parts, device=device)[:count]] = True
    return hidden


@torch.no_grad()
def average_part(vit: Any, large: Tensor) -> Tensor:
    """The average embedding of the parts of some cuts, before any block."""
    return vit.embeddings.patch_embeddings(large).mean((0, 1))


class Study(nn.Module):
    """The student, its teacher and the original, and one step of learning.

    `filler` is what hidden parts are filled with at first: see `average_part`.
    """

    def __init__(self, vit: Any, settings: Settings, filler: Tensor):
        super().__init__()
        if not 0 <= settings.head_steps < settings.steps:
            raise ValueError("the head's own steps must leave some for DINOv2")
        self.settings = settings
        self.original = copy.deepcopy(vit).requires_grad_(False).eval()
        self.student = copy.deepcopy(vit)
        add_layers(self.student, settings.rank)
        token = self.student.embeddings.mask_token
        with torch.no_grad():
            token.copy_(filler.reshape(token.shape))
        token.requires_grad_(True)
        self.head = Head(vit.config.hidden_size, settings.prototypes)
        self.teacher = copy.deepcopy(self.student).requires_grad_(False).eval()
        self.teacher_head = copy.deepcopy(self.head).requires_grad_(False)
        self.whole = Target(settings.prototypes)
        self.parts = Target(settings.prototypes)

    def losses(self, large: Tensor, small: Tensor, step: int) -> dict[str, Tensor]:
        """`large` holds every picture's first cut, then every second one."""
        n = len(large) // 2
        warm = min(1.0, step / max(1, 0.3 * self.settings.steps))
        temperature = 0.04 + 0.03 * warm
        size = self.original.config.patch_size
        count = (large.shape[-2] // size) * (large.shape[-1] // size)
        hidden = hide(len(large), count, self.settings.hidden, large.device)
        with torch.no_grad():
            seen = self.teacher(pixel_values=large).last_hidden_state
            answers = self.whole(self.teacher_head(seen[:, 0]), temperature)
            first, second = answers[:n], answers[n:]
            behind = self.teacher_head(seen[:, 1:][hidden])
            behind = self.parts(behind, temperature)
            before = self.original(pixel_values=large).last_hidden_state[:, 1:]
        view = self.student(pixel_values=large, bool_masked_pos=hidden)
        view = view.last_hidden_state
        tiny = self.student(pixel_values=small).last_hidden_state[:, 0]
        ours = self.head(view[:, 0])
        pairs = [mismatch(ours[:n], second), mismatch(ours[n:], first)]
        for one in self.head(tiny).split(n):
            pairs += [mismatch(one, first), mismatch(one, second)]
        open_cuts = ~hidden.any(1)  # hiding moves similarities too: that is no drift
        return {
            "cuts": torch.stack(pairs).mean(),
            # Half: DINOv2 divides by all large cuts, and half of them hide nothing.
            "hidden": mismatch(self.head(view[:, 1:][hidden]), behind) / 2,
            "crowding": crowding(view[:n, 0]) + crowding(view[n:, 0]),
            "drift": drift(view[open_cuts, 1:], before[open_cuts]),
            # Only for the log. The same answer for every picture: `variety` near 0.
            # No answer preferred: `doubt` near the log of their number.
            "variety": entropy(answers.mean(0, keepdim=True)) - entropy(answers),
            "doubt": entropy(answers),
        }

    def total(self, losses: dict[str, Tensor]) -> Tensor:
        extra = self.settings.spread * losses["crowding"]
        return (
            losses["cuts"]
            + losses["hidden"]
            + extra
            + self.settings.hold * losses["drift"]
        )

    def groups(self) -> list[dict[str, Any]]:
        """Weights for the optimiser; DINOv2's come first.

        Only the head's decay: decay would pull DINOv2 away from the original.
        """
        vit = [p for p in self.student.parameters() if p.requires_grad]
        return [
            {
                "params": vit,
                "lr": 0.0,
                "peak": self.settings.learning_rate,
                "weight_decay": 0.0,
            },
            {
                "params": list(self.head.parameters()),
                "lr": 0.0,
                "peak": self.settings.head_learning_rate,
                "weight_decay": self.settings.weight_decay,
            },
        ]

    def set_rates(self, optimiser: torch.optim.Optimizer, step: int) -> None:
        """Warm up over a tenth of the run, then fall to zero along a cosine.

        DINOv2 stays still until the new head has had its own steps.
        """
        vit, head = optimiser.param_groups
        for group, start in ((vit, self.settings.head_steps), (head, 0)):
            length = self.settings.steps - start
            done = (step - start) / length
            warm = min(1.0, max(0.0, (step - start + 1) / (0.1 * length)))
            group["lr"] = (
                group["peak"] * warm * (1 + math.cos(math.pi * max(0, done))) / 2
            )

    @torch.no_grad()
    def follow(self, step: int) -> None:
        """Move the teacher a little towards the student."""
        done = step / self.settings.steps
        keep = 1 - (1 - self.settings.momentum) * (1 + math.cos(math.pi * done)) / 2
        for theirs, ours in (
            (self.teacher, self.student),
            (self.teacher_head, self.head),
        ):
            for average, new in zip(
                theirs.parameters(), ours.parameters(), strict=True
            ):
                average.lerp_(new, 1 - keep)

    def result(self) -> Any:
        """The teacher, in the shape DINOv2 came in: what the detector starts from."""
        plain = merge_layers(self.teacher)
        released = self.original.embeddings.mask_token  # a detector hides nothing
        plain.embeddings.mask_token.data.copy_(released)
        return plain
