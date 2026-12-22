<div align="center">
  <h1 style="display: inline-block; margin: 0;">The Relevance Trap: Self-Confirmation Drives Hallucination in Visual Token Pruning</h1>
</div>

<h4 align="center">

Chaehee Song,
Seokil Ham,
Wonjun Lee,
Changick Kim

Korea Advanced Institute of Science and Technology (KAIST)

</h4>

<div align="center">

[![Project Page](https://img.shields.io/badge/Project-Page-0F7F72.svg)](https://chssong.github.io/relevance-trap/)
[![Paper](https://img.shields.io/badge/arXiv-2612.34553-AD1C18.svg?logo=arXiv)](https://arxiv.org/abs/2612.34553)
![AAAI 2027](https://img.shields.io/badge/AAAI-2027-1F4E79.svg)
</div>

## News
* **`2026.12`** Our paper has been accepted to **AAAI 2027**! 🎉
* **`2026.12`** Code is released!

## Overview

Keeping only the most query-relevant visual tokens can make a multimodal LLM *confirm* the question instead of *verifying* it.
We call this failure **self-confirmation** and propose **SHARP**, a training-free, concentration-adaptive pruning method that mitigates it.

## Preparation

1. Clone this repository.

```bash
git clone https://github.com/chssong/relevance-trap.git
cd relevance-trap
```

2. Environment setup

```bash
conda env create -f environment.yml
conda activate sharp
```

3. Prepare model and data

**Required data & models**
- Model: [LLaVA-1.5-7B](https://huggingface.co/liuhaotian/llava-v1.5-7b)
- Images: COCO `val2014`
- Annotations: POPE COCO annotation files (`coco_pope_random.json`, `coco_pope_popular.json`, `coco_pope_adversarial.json`) from [POPE](https://github.com/RUCAIBox/POPE)
- Questions: `playground/data/eval/pope/llava_pope_test.jsonl` (included)

Set the paths in `scripts/run_pope_sharp.sh`, or pass them as environment variables (see below).

## Running SHARP on POPE

```bash
CUDA_VISIBLE_DEVICES=0 \
MODEL_PATH=/path/to/llava-v1.5-7b \
IMAGE_FOLDER=/path/to/coco/val2014 \
ANNOTATION_DIR=/path/to/pope/coco \
bash scripts/run_pope_sharp.sh
```

Outputs: `outputs/sharp_n64/merge.jsonl` + POPE F1 for the three splits printed at the end.

<details>
<summary>Hyperparameters</summary>

SHARP has exactly **two** hyperparameters. Both quotas scale with the per-image
relevance concentration `C` (measured from the relevance entropy over the top-`T` set):

| Variable | Default | Description |
|---|---|---|
| `RSR_SWAP_MAX` | `0.25` | **alpha**, context-restoration budget. The `n_s = round(alpha*T*C)` lowest-relevance kept tokens are replaced by salient, non-redundant scene tokens. |
| `RSR_BETA` | `0.5` | **beta**, attenuation coefficient. The top `n_h = round(beta*T*C)` most-relevant embeddings are scaled by `(1 - beta*C)`; a single `beta` sets both the count and the strength. |

`T` is the visual-token budget (`--visual_token_num`; set to 64 via `TOKEN` in `scripts/run_pope_sharp.sh`).

</details>

Method implementation: `llava/model/comp_pruner.py` (`run_complementary_pruning`).

## Acknowledgement

This code is built on [LLaVA](https://github.com/haotian-liu/LLaVA). We thank the authors for releasing their code.
