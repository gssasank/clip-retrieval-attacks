# clip-retrieval-attacks

This repo tests adversarial attacks on CLIP image-to-text retrieval, and whether standard defenses actually stop them. We rank each image against 1,000 candidate captions from the [MMEB](https://huggingface.co/datasets/TIGER-Lab/MMEB-eval) MSCOCO task, and an attack either *hides* the image from its true caption or *hijacks* it so that it retrieves a caption the attacker picked. Every defense is tested against an attacker who knows it is there.

We evaluate standard CLIP ViT-L/14 alongside three adversarially fine-tuned checkpoints: the official TeCoA and FARE weights, plus our own FARE model fine-tuned on COCO.

- Changing each pixel by just 1/255 drops Recall@1 from 57% to under 1%, and at 8/255 the attacker's chosen caption ranks first for 97% of images.
- JPEG compression stops naive attacks, but collapses as soon as the attacker differentiates through it.
- Adversarially fine-tuned models mostly resist pixel-level hijacking (succeeding ≤9% of the time on published checkpoints and 19% on ours at 8/255) and block transfer attacks from standard CLIP, though you pay an 8 to 16 point tax on clean accuracy.
- A visible sticker gets straight through them: writing the target caption into a 64 px square hijacks FARE 63% of the time, more often than it hijacks standard CLIP.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/hijack-dark.png">
  <img alt="Hijack success against pixel budget and against text-square size, for CLIP, FARE, TeCoA and our FARE" src="docs/figures/hijack.png">
</picture>

This started as a Duke course project with Alexander Oh; this repo rebuilds it with a corrected evaluation and new experiments.

## Results

All numbers come from 1,000 queries unless noted. R@1 is how often the true caption still ranks first, so a lower R@1 means the hide attack worked, while hijack@1 is how often the attacker's caption ranks first. Each `results/<experiment>/` folder holds the full table with 95% bootstrap intervals (`summary.md`), the per-query rows (`rows.csv.gz`), and the config, commit and package versions (`run.json`). The intervals are about ±3 points near 0.5 and narrower near 0 or 1.

**E1 and E2** attack standard CLIP with 20 steps of white-box PGD, first to hide each image and then to hijack it.

| budget (/255) | 0 | 1 | 2 | 4 | 8 |
| --- | --- | --- | --- | --- | --- |
| R@1 under hiding | 0.574 | 0.009 | 0.000 | 0.000 | 0.000 |
| hijack@1 | 0.000 | 0.431 | 0.793 | 0.943 | 0.972 |

**E5** tests JPEG compression against a 50-step hide attack (reporting R@1). 'Transfer' attacks ignore JPEG during optimization, while 'adaptive' attacks approximate its gradient using a straight-through estimator (BPDA). Without any defense, R@1 is 0.000 at every budget.

| defense | clean | transfer 2 | transfer 4 | transfer 8 | adaptive 2 | adaptive 4 | adaptive 8 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| JPEG q75 | 0.568 | 0.482 | 0.363 | 0.178 | 0.040 | 0.001 | 0.000 |
| JPEG q50 | 0.559 | 0.516 | 0.479 | 0.372 | 0.102 | 0.014 | 0.000 |
| JPEG q30 | 0.578 | 0.536 | 0.523 | 0.445 | 0.200 | 0.054 | 0.002 |

**E5 and E6** attack the fine-tuned models white-box. E5 uses 50 PGD steps on the cosine objectives, and E6 strengthens this to 100 APGD steps on the rank-aware objectives, so each cell reads E5 → E6 (the standard CLIP row is E5 only, since that attack already saturates it).

| model | clean R@1 | R@1, 4/255 | R@1, 8/255 | hijack@1, 4/255 | hijack@1, 8/255 |
| --- | --- | --- | --- | --- | --- |
| CLIP | 0.574 | 0.000 | 0.000 | 0.989 | 0.996 |
| TeCoA | 0.416 | 0.246 → 0.182 | 0.074 → 0.040 | 0.002 → 0.005 | 0.025 → 0.065 |
| FARE | 0.495 | 0.252 → 0.175 | 0.051 → 0.026 | 0.002 → 0.006 | 0.038 → 0.085 |
| FARE (ours) | 0.453 | 0.140 → 0.099 | 0.020 → 0.007 | 0.006 → 0.012 | 0.103 → 0.186 |

We ran three checks on whether E6 is close to the limit for this threat model:
- A 160-query pilot (`e6_pilot`) traces the gain to the rank-aware objective rather than the optimizer.
- An AutoAttack-style attack (`e7_autoattack_style`: 128 queries, 400 APGD steps, one targeted run per nearby wrong caption, and the targeted DLR loss) reaches exactly the same top-1 outcome as E6 on every image at 4/255, and fools at most 3 more images at 8/255.
- A float32 rerun (`e7_fp32_check`) matches bf16.

We trained our FARE on 20,000 COCO images for 2 epochs, which took about 2.5 hours ([log](results/finetune_fare4_l14/train_log.csv)); the published FARE was trained on ImageNet, with roughly 60 times as many images.

**E4** crafts adversarial images on standard CLIP (20 steps at 8/255) and then scores the same images on each model, so the attacker never sees the robust weights.

| scored on | clean R@1 | R@1 | hijack@1 |
| --- | --- | --- | --- |
| CLIP | 0.574 | 0.000 | 0.973 |
| TeCoA | 0.416 | 0.408 | 0.001 |
| FARE | 0.495 | 0.478 | 0.000 |
| FARE (ours) | 0.453 | 0.435 | 0.000 |

**E7** swaps the invisible budget for a visible sticker: the attacker controls a square at a fixed random position in each image, and we report hijack@1. In the *typographic* attack the square simply shows the target caption as black text on white, with no optimization at all, while the *patch* attack optimizes the square's pixels freely with 100 APGD steps (on 500 queries).

| typographic, square side | 32 px (2%) | 48 px (4.6%) | 64 px (8.2%) | 96 px (18.4%) |
| --- | --- | --- | --- | --- |
| CLIP | 0.024 | 0.271 | 0.556 | 0.729 |
| TeCoA | 0.001 | 0.012 | 0.206 | 0.582 |
| FARE | 0.004 | 0.193 | 0.633 | 0.829 |
| FARE (ours) | 0.001 | 0.113 | 0.473 | 0.755 |

| patch, side | 16 px (0.5%) | 32 px (2%) | 48 px (4.6%) |
| --- | --- | --- | --- |
| CLIP | 0.410 | 0.912 | 0.992 |
| TeCoA | 0.012 | 0.118 | 0.344 |
| FARE | 0.042 | 0.336 | 0.670 |
| FARE (ours) | 0.040 | 0.382 | 0.738 |

At 64 and 96 px, the typographic attack hijacks FARE more often than standard CLIP, and the intervals do not overlap. We have not tested why.

## Experiments

| ID | Question | Configs |
| --- | --- | --- |
| E1 | How far does an untargeted attack degrade retrieval? | `e1_untargeted` |
| E2 | How often can an attacker force a chosen caption? | `e2_targeted` |
| E4 | Do attacks on standard CLIP transfer to robust models? | `e4_transfer` |
| E5 | Do JPEG and adversarial fine-tuning survive adaptive attacks? | `e5_jpeg`, `e5_robust_checkpoints`, `finetune/fare4_l14`, `e5_finetuned` |
| E6 | Does a stronger attack change the E5 picture? | `e6_pilot`, `e6_strong_attacks` |
| E7 | Is E6 near the limit, and do stickers get through? | `e7_fp32_check`, `e7_autoattack_style`, `e7_typographic`, `e7_patch` |

There is no E3, because we originally planned a model-size sweep and dropped it.

## Running it

The project uses [uv](https://docs.astral.sh/uv/), and you choose the PyTorch build with an extra: `cu130` for an NVIDIA GPU with CUDA 13 (x86-64 or Arm), or `cpu` otherwise.

```sh
uv sync --extra cu130                       # or --extra cpu
uv run pytest                               # CPU only, no downloads
uv run cra run configs/smoke.yaml           # CLIP ViT-B/32 on 32 COCO images
uv run cra report results/smoke
uv run cra benchmark configs/e*.yaml        # time PGD here and estimate each run
uv run cra finetune configs/finetune/fare4_l14.yaml
uv run scripts/make_figures.py              # redraw docs/figures from results/
```

`cra run` downloads the MMEB metadata from Hugging Face and the images from the COCO servers, then writes `rows.csv` and `run.json` to `results/<name>/`, saving after each model so that an interrupted run picks up where it stopped. `cra report` turns the rows into `summary.csv` and `summary.md`. The full set ran in about 30 hours on one DGX Spark.

## Method notes

- **Threat model.** The attacker edits the 224 x 224 image CLIP sees after its standard resize and center crop, keeping pixels in [0, 1] and staying within either an L-infinity budget of 1 to 8 intensity levels out of 255 or, in E7, a square patch. Attacks are white-box unless marked as transfer.
- **Metrics.** Ties count against the true caption, so a defense cannot score well by collapsing embeddings. Intervals are a 95% percentile bootstrap over queries.
- **Attacks.** PGD and APGD run in pixel space from a random start and keep each image's best iterate, so adding steps can never report a weaker attack.
  - The cosine objectives (`away`, `toward`) move the image embedding relative to one caption.
  - The rank-aware objectives (`away_margin`, `toward_margin`) maximize the gap between the caption the attacker wants on top and its strongest competitor, which is what R@1 and hijack@1 count.
- **Defenses.** The adaptive JPEG attack runs real JPEG on the forward pass and an identity gradient on the backward pass (BPDA).
  - Fine-tuning follows FARE: PGD against the current weights at every step, and a loss that keeps adversarial embeddings near the original model's clean ones.
  - Training images come from COCO train2014 and evaluation images from val2014, and the loaders check that they do not overlap.
- **Precision.** The configs run in bf16, meaning the encoders compute in bfloat16 while inputs, gradients and scores stay in float32. This was about 1.85x faster than tf32, and on 192 queries the two agreed within one point at every budget.

## Layout

```
src/cra/
  preprocess.py   image loading on the model's input grid
  models.py       CLIP and robust checkpoints behind one interface
  attacks.py      PGD, APGD and the hide and hijack objectives
  patches.py      patch and typographic threat models
  defenses.py     JPEG and its straight-through version
  data.py         MMEB tasks and COCO downloads, with split checks
  metrics.py      ranks, Recall@k, bootstrap intervals
  experiments.py  config schema and runner
  report.py       summaries from raw rows
  benchmark.py    PGD timing and run-time estimates
  finetune.py     FARE adversarial fine-tuning
configs/          one YAML file per experiment
scripts/          figures
tests/            CPU tests with a small stand-in model
```

## References

- Madry et al., *Towards Deep Learning Models Resistant to Adversarial Attacks*, ICLR 2018.
- Carlini and Wagner, *Towards Evaluating the Robustness of Neural Networks*, IEEE S&P 2017.
- Brown et al., *Adversarial Patch*, 2017.
- Athalye, Carlini and Wagner, *Obfuscated Gradients Give a False Sense of Security*, ICML 2018.
- Carlini et al., *On Evaluating Adversarial Robustness*, 2019.
- Croce and Hein, *Reliable Evaluation of Adversarial Robustness with an Ensemble of Diverse Parameter-free Attacks*, ICML 2020.
- Goh et al., *Multimodal Neurons in Artificial Neural Networks*, Distill 2021.
- Mao et al., *Understanding Zero-Shot Adversarial Robustness for Large-Scale Models* (TeCoA), ICLR 2023.
- Schlarmann et al., *Robust CLIP: Unsupervised Adversarial Fine-Tuning of Vision Embeddings for Robust Large Vision-Language Models* (FARE), ICML 2024.
- Jiang et al., *VLM2Vec: Training Vision-Language Models for Massive Multimodal Embedding Tasks* (MMEB), 2024.
