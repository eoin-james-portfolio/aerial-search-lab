# second-look

A detector proposes boxes, and a pretrained vision model looks at each one up
close and scores it again. The boxes never change, only their scores.

## Goal

Find out whether a large pretrained model can tell people from things that only
look like people, so that more people are found at the same few false alarms
([milestone 06](../../milestones/06-cut-false-alarms.md)).

## Approach

1. `train-baseline --box-labelled` trains the detector on the few labels and saves
   its boxes on the labelled training, validation and test frames.
2. The boxes are merged at IoU 0.1. A square of twice the box's longer side is cut
   around each, padded at the frame's edge and resized to 224 px.
3. SigLIP 2's image tower (`google/siglip2-base-patch16-224`, Apache-2.0) and one
   linear layer score each crop. Arm `frozen` trains the linear layer alone. Arm
   `lora` also trains a low-rank change to the tower's attention
   ([LoRA](https://arxiv.org/abs/2106.09685)).
4. The final score is detector^(1 - w) × crop^w. The training step and w are
   chosen on the validation frames, by recall at 0.1 false alarms per image.
5. The test boxes are scored once.

All settings are in `src/second_look/recipe.py`, fixed before the first run. A
normal run refuses any other.

**What teaches the model:**

| Crop | Boxes |
|---|---|
| Person | Labelled people, jittered four times each; detector boxes with IoU of at least 0.5 with a person |
| Not a person | Detector boxes with IoU under 0.1 with every person and at most a quarter inside one; random background boxes the size of people |
| Left out | Every box in between |

## Expected results

The lines that count as success or failure are in the milestone's Kill section,
written before the first run. `tools/second_look_verdict.py` applies them.

## Run

```bash
uv sync --dev
uv run aerial-search train-baseline thermal --percent 10 --input tiled --tile-zoom 2 \
  --steps 600 --fold 210924_FHL --seed 7 --box-labelled --device cuda --run-name detector
uv run aerial-search second-look lora --detector-run outputs/detector --seed 7 --device cuda
uv run pytest projects/second-look
```

The trial's runs are the plan `milestone-06-trial` in `tools/kaggle_job.py`.

A run writes `test_predictions.jsonl`, `detection_metrics.json`, the loss and validation grid in
`training.json`, the trained weights in `second_look.pt`, and the model's size and
milliseconds per crop in `run.json`. It cannot be resumed.

## Results

Not yet measured.

## Status (2026-12-25)

- Done: the code for the trial.
- Next: the trial, on two sites and both cameras.
