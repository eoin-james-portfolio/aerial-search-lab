# Options for each part of the pipeline

What each part of the detector could be, from small to large, and why the first
choice was made. It is a pool of ideas, not a plan: `project.md` decides what
runs, one question at a time. "Likelihood" is a judgement of how likely an option
is to be tried here, not a measured result.

```mermaid
flowchart LR
  A[Picture] --> B[1. Prepare it] --> C[2. Pretrained model] --> D[3. Detector] --> E[Boxes]
  F[4. Labels and footage] --> G[5. Training method] --> C
  G --> D
  E --> H[6. Where it runs]
```

## What runs today

| Part | Now | Why it was picked first |
|---|---|---|
| 1. Prepare the picture | Cut into overlapping pieces; heat pictures enlarged 2 times | Milestone 04: more people found with both cameras |
| 2. Pretrained model | MobileNetV3, a small image network | Small enough for a laptop, and quick to repeat |
| 3. Detector | Faster R-CNN, already trained on COCO (everyday photographs) | A standard method. It beat a large pretrained model used as it comes (milestone 02) |
| 4. Labels | 10% of WiSARD's boxes; the rest are hidden | Copies a team with little time to label |
| 5. Training method | Fine-tuning on labels only; self-training is under test | The simplest baseline, then the cheapest test of unlabelled footage |
| 6. Where it runs | Recorded footage only | The model is proven first |

**Which layers are trained.** Nothing is stacked on top as a separate model. The
detector starts from its COCO weights. The first 7 of the image network's 17 blocks
stay fixed; early layers respond mostly to simple edges and textures. The other
blocks and all of the detector parts are adjusted on drone footage, which is over
99% of the model's 19 million adjustable numbers. Only the final
"person or background" layer starts from nothing.

## The options

Ordered from small to large within each part.

### Pretrained model

| Option | For | Against | Likelihood |
|---|---|---|---|
| MobileNetV3 (now) | Small and quick | Limited capacity for detail | In use |
| ResNet-50 | Well understood, stronger | Slower; still from everyday photographs | High, as a cheap comparison |
| [SigLIP 2](https://arxiv.org/abs/2502.14786) adapted with [LoRA](https://arxiv.org/abs/2106.09685), which trains small add-on layers | Learned from far more images | Lost in milestone 02 when nothing in it was adapted | Planned, milestone 06 |
| [DINOv3](https://arxiv.org/abs/2508.10104) | Learned without labels; made for detailed features | Large; licence to be checked | Medium, version 2 |

### Detector

| Option | For | Against | Likelihood |
|---|---|---|---|
| Faster R-CNN (now) | Standard and forgiving with little data | Default settings suit larger objects | In use |
| RetinaNet or FCOS | Already supported by this repo's code | No clear reason yet to expect a gain | Low |
| [RT-DETR](https://arxiv.org/abs/2304.08069) | Newer, built for real-time use | May need more data | Medium, versions 2 and 3 |

### Training method

| Option | For | Against | Likelihood |
|---|---|---|---|
| Labels only (now) | Simple; the score to beat | Ignores most of the footage | In use |
| Self-training, one round | Cheapest use of unlabelled footage | Can repeat its own mistakes | Now, milestone 05 |
| Self-training, several rounds | Each round may label better than the last | Mistakes can build up | Next, if one round helps |
| Teacher and student trained together ([Unbiased Teacher](https://arxiv.org/abs/2102.09480), [Soft Teacher](https://arxiv.org/abs/2106.09018)) | The labels improve during training | More parts to tune | Medium, if one round helps |
| A person checks the most doubtful guesses (active learning) | Spends labelling time where it counts | Needs a person in the loop | Medium |
| Self-supervised pretraining on drone footage | Uses no labels at all | Needs more GPU time | Planned, milestone 07 |

### Picture and data

| Option | For | Against | Likelihood |
|---|---|---|---|
| Overlapping pieces ([SAHI](https://arxiv.org/abs/2202.06934) is a published version) | Tiny people stay visible | Many looks per picture, so slow | In use |
| Colour and heat together | One camera may see what the other misses | Needs well aligned pairs | High, version 2 |
| Several frames in a row | Movement separates a person from a rock | New model and evaluation work | High, version 2 |
| More public drone footage | New places and heights | Licences and label styles differ | Medium |

### Where it runs

| Option | For | Against | Likelihood |
|---|---|---|---|
| Small model on the drone | Works without a radio link | Limited computing power | Version 3 |
| Footage streamed to a computer on the ground | Allows a large model | Depends on the link | Version 3 |
| The drone picks places, the ground decides | Little data to send | Two models to maintain | Version 3 |

## Keeping this current

At the end of each milestone, move what was tried, add the result, and change the
likelihoods it affects.
