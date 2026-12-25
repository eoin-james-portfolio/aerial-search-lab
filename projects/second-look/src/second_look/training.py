"""Training the second look and choosing its step and mix, on labelled frames only."""

from __future__ import annotations

import time
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from aerial_search import runner
from aerial_search.evaluation.detection import Prediction

from second_look import crops as cropping
from second_look.model import SecondLook
from second_look.recipe import Recipe

AT_ONCE = 256  # crops per forward pass when only scoring


def boxes_of(predictions: Sequence[Prediction]) -> list[np.ndarray]:
    return [np.asarray(p.boxes) for p in predictions]


def mix(prediction: Prediction, logits: np.ndarray, weight: float) -> Prediction:
    """The same boxes, scored detector^(1 - weight) * crop^weight."""
    if weight == 0:
        return prediction
    crop = -np.logaddexp(0, -logits.astype(np.float64))  # log of the sigmoid
    detector = np.log(prediction.scores)
    scores = np.exp((1 - weight) * detector + weight * crop)
    return Prediction(prediction.image_id, prediction.boxes, scores)


def look(
    model: SecondLook, frames: Iterable[list[np.ndarray]], device: torch.device
) -> tuple[list[np.ndarray], float]:
    """Each frame's logits, one per crop in order, and the model's seconds."""
    counts: list[int] = []
    held: list[np.ndarray] = []
    logits: list[np.ndarray] = [np.empty(0, dtype=np.float32)]
    seconds = 0.0

    def run(batch: list[np.ndarray]) -> None:
        nonlocal seconds
        pixels = cropping.to_input(batch)
        start = time.perf_counter()
        with torch.no_grad():
            logits.append(model(pixels.to(device)).cpu().numpy())
        seconds += time.perf_counter() - start

    for crops in frames:
        counts.append(len(crops))
        held += crops
        while len(held) >= AT_ONCE:
            run(held[:AT_ONCE])
            del held[:AT_ONCE]
    if held:
        run(held)
    return np.split(np.concatenate(logits), np.cumsum(counts)[:-1]), seconds


def choose(
    records: Sequence[dict],
    detected: Sequence[Prediction],
    logits: Sequence[np.ndarray],
    weights: Sequence[float],
    step: int,
) -> list[dict[str, Any]]:
    """The validation scores of every mix at one step."""
    rows = []
    for weight in weights:
        mixed = [mix(p, z, weight) for p, z in zip(detected, logits, strict=True)]
        overall = runner.score(records, mixed).overall
        if not overall.n_ground_truth:
            raise ValueError("the validation frames show no person")
        rows.append(
            {
                "step": step,
                "weight": weight,
                "recall_at_0.1": overall.recall_at_fppi[0.1],
                "recall_at_1": overall.recall_at_fppi[1.0],
                "ap_iou25": overall.ap_iou25,
            }
        )
    return rows


def best_row(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Recall at 0.1 false alarms per image; ties by ap_iou25, then the earlier
    step, then the smaller share of the crop score."""
    return min(
        rows,
        key=lambda r: (-r["recall_at_0.1"], -r["ap_iou25"], r["step"], r["weight"]),
    )


def train(
    model: SecondLook,
    crops: Sequence[np.ndarray],
    labels: np.ndarray,
    validate: Callable[[int], list[dict[str, Any]]],
    recipe: Recipe,
    seed: int,
    device: torch.device,
) -> dict[str, Any]:
    """AdamW on half people, half not. The best step's weights are put back."""
    half = recipe.batch_size // 2
    sides = [
        np.flatnonzero(labels == kind)
        for kind in (cropping.PERSON, cropping.NOT_PERSON)
    ]
    if min(len(side) for side in sides) < half:
        raise ValueError(f"{[len(s) for s in sides]} crops; a batch needs {half} each")
    orders = [
        runner.batch_order(len(side), half, recipe.steps, seed + n)
        for n, side in enumerate(sides)
    ]
    lora = [p for n, p in model.tower.named_parameters() if p.requires_grad]
    groups = [{"params": list(model.head.parameters()), "lr": recipe.head_lr}]
    if lora:
        groups.append({"params": lora, "lr": recipe.lora_lr})
    optimiser = torch.optim.AdamW(groups, weight_decay=recipe.weight_decay)

    def rate(done: int) -> float:
        warm = (done + 1) / recipe.warmup_steps
        left = (done - recipe.warmup_steps) / max(recipe.steps - recipe.warmup_steps, 1)
        return min(warm, 0.5 * (1 + np.cos(np.pi * np.clip(left, 0, 1))))

    schedule = torch.optim.lr_scheduler.LambdaLR(optimiser, rate)
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")
    target = torch.tensor([1.0] * half + [0.0] * half, device=device)
    history: dict[str, Any] = {"loss": [], "validation": []}
    best: dict[str, Any] | None = None
    state = None
    for step, picks in enumerate(zip(*orders, strict=True), start=1):
        chosen = np.concatenate([s[p] for s, p in zip(sides, picks, strict=True)])
        pixels = cropping.to_input([crops[i] for i in chosen]).to(device)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(
            model(pixels), target
        )
        if not torch.isfinite(loss):
            raise FloatingPointError(f"loss {loss.item()} at step {step}")
        optimiser.zero_grad()
        scaler.scale(loss).backward()
        scaler.step(optimiser)
        scaler.update()
        schedule.step()
        history["loss"].append(float(loss.item()))
        if step % recipe.eval_every == 0 or step == recipe.steps:
            rows = validate(step)
            history["validation"] += rows
            row = best_row([*rows, *([best] if best else [])])
            if row is not best:
                best, state = row, model.trained()
            print(f"step {step}: loss {history['loss'][-1]:.4f}, {row}", flush=True)
    assert best is not None
    assert state is not None
    model.load_state_dict(state, strict=False)
    return {**history, "best_step": best["step"], "best_weight": best["weight"]}


def fit(
    model: SecondLook,
    records: dict[str, list[dict]],
    boxes: dict[str, list[Prediction]],
    data_root: Path,
    recipe: Recipe,
    seed: int,
    device: torch.device,
    workers: int,
) -> dict[str, Any]:
    """Train and choose the step and mix. Refuses to be given the test frames."""
    if set(records) != {"train", "validation"} or set(boxes) != set(records):
        raise ValueError("only training and validation frames may be learnt from")

    def cut(role: str, kept: Sequence[np.ndarray]):
        return cropping.frame_crops(
            records[role], kept, data_root, recipe.context, workers
        )

    kept, kinds = cropping.training_boxes(
        records["train"], boxes_of(boxes["train"]), recipe, seed
    )
    crops = [crop for frame in cut("train", kept) for crop in frame]
    labels = np.concatenate(kinds)
    detected = boxes["validation"]
    held_out = list(cut("validation", boxes_of(detected)))

    def validate(step: int) -> list[dict[str, Any]]:
        logits, _ = look(model, held_out, device)
        return choose(records["validation"], detected, logits, recipe.weights, step)

    history = train(model, crops, labels, validate, recipe, seed, device)
    history["people_crops"] = int((labels == cropping.PERSON).sum())
    history["other_crops"] = int((labels == cropping.NOT_PERSON).sum())
    history["validation_frames"] = len(held_out)
    return history
