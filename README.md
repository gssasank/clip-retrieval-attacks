# clip-retrieval-attacks

Adversarial attacks on CLIP image-to-text retrieval, and the defenses that are supposed to stop them. Each image is ranked against 1,000 candidate captions from the [MMEB](https://huggingface.co/datasets/TIGER-Lab/MMEB-eval) MSCOCO task. An attack either *hides* the image from its true caption or *hijacks* it, making it retrieve a caption the attacker picked. Defenses are tested against attackers who know about them.

The model is CLIP ViT-L/14, alongside three adversarially fine-tuned versions: TeCoA and FARE as published, and a FARE model trained here.

- Changing each pixel by 1/255 drops Recall@1 from 57% to under 1%. At 8/255, the attacker's caption ranks first for 97% of images.
- JPEG compression stops attacks that ignore it. It fails against attacks made through it.
- The fine-tuned models resist pixel-level hijacking. At 8/255 it succeeds at most 9% of the time against the published ones and 19% against ours. Their clean accuracy is 8 to 16 points lower. Attacks crafted on standard CLIP do not transfer to them.
- A visible sticker gets through. Writing the target caption into a 64 px square hijacks FARE 63% of the time, more often than it hijacks standard CLIP.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/hijack-dark.png">
  <img alt="Hijack success against pixel budget and against text-square size, for CLIP, FARE, TeCoA and our FARE" src="docs/figures/hijack.png">
</picture>

This started as a Duke course project with Alexander Oh. This repository rebuilds it with a corrected evaluation and new experiments.

## Results

All numbers are from 1,000 queries unless noted. R@1 is how often the true caption still ranks first, so lower means the hide attack worked. Hijack@1 is how often the attacker's caption ranks first. Each `results/<experiment>/` folder has the full table with 95% bootstrap intervals (`summary.md`), per-query rows (`rows.csv.gz`), and the config, commit and versions (`run.json`). Intervals are about ±3 points near 0.5 and narrower near 0 or 1.

**E1, E2: standard CLIP.** White-box PGD, 20 steps.

| budget (/255) | 0 | 1 | 2 | 4 | 8 |
| --- | --- | --- | --- | --- | --- |
| R@1 under hiding | 0.574 | 0.009 | 0.000 | 0.000 | 0.000 |
| hijack@1 | 0.000 | 0.431 | 0.793 | 0.943 | 0.972 |

**E5: JPEG.** Hide attack, 50 steps, R@1. A *transfer* attack ignores JPEG; an *adaptive* attack goes through it with a straight-through gradient. With no defense, R@1 is 0.000 at every budget.

| defense | clean | transfer 2 | transfer 4 | transfer 8 | adaptive 2 | adaptive 4 | adaptive 8 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| JPEG q75 | 0.568 | 0.482 | 0.363 | 0.178 | 0.040 | 0.001 | 0.000 |
| JPEG q50 | 0.559 | 0.516 | 0.479 | 0.372 | 0.102 | 0.014 | 0.000 |
| JPEG q30 | 0.578 | 0.536 | 0.523 | 0.445 | 0.200 | 0.054 | 0.002 |

**E5, E6: fine-tuned models under white-box attack.** E5 uses 50 PGD steps with the cosine objectives; E6 uses 100 APGD steps with the rank-aware objectives. Cells show E5 → E6. The standard CLIP row is E5 only.

| model | clean R@1 | R@1, 4/255 | R@1, 8/255 | hijack@1, 4/255 | hijack@1, 8/255 |
| --- | --- | --- | --- | --- | --- |
| CLIP | 0.574 | 0.000 | 0.000 | 0.989 | 0.996 |
| TeCoA | 0.416 | 0.246 → 0.182 | 0.074 → 0.040 | 0.002 → 0.005 | 0.025 → 0.065 |
| FARE | 0.495 | 0.252 → 0.175 | 0.051 → 0.026 | 0.002 → 0.006 | 0.038 → 0.085 |
| FARE (ours) | 0.453 | 0.140 → 0.099 | 0.020 → 0.007 | 0.006 → 0.012 | 0.103 → 0.186 |

Three checks on whether E6 is near the limit for this threat model:
- A 160-query pilot (`e6_pilot`) traces the gain to the rank-aware objective, not the optimizer.
- An AutoAttack-style attack (`e7_autoattack_style`) gives the same top-1 outcome as E6 on every image at 4/255. It ran on 128 queries with 400 APGD steps, one targeted run per close wrong caption, and the targeted DLR loss. At 8/255 it fools at most 3 more images.
- A float32 rerun (`e7_fp32_check`) matches bf16.

Our FARE was trained on 20,000 COCO images for 2 epochs (about 2.5 hours, [log](results/finetune_fare4_l14/train_log.csv)). The published FARE was trained on ImageNet.

**E4: transfer.** Adversarial images are crafted on standard CLIP (20 steps) and scored on each model at 8/255.

| scored on | clean R@1 | R@1 | hijack@1 |
| --- | --- | --- | --- |
| CLIP | 0.574 | 0.000 | 0.973 |
| TeCoA | 0.416 | 0.408 | 0.001 |
| FARE | 0.495 | 0.478 | 0.000 |
| FARE (ours) | 0.453 | 0.435 | 0.000 |

**E7: stickers.** The attacker controls a square at a fixed random position per image. The tables give hijack@1. In the *typographic* attack the square shows the target caption as black text on white, with no optimization. The *patch* attack optimizes the square freely with 100 APGD steps, on 500 queries.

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

There is no E3. A model-size sweep was planned and dropped.

## Running it

The project uses [uv](https://docs.astral.sh/uv/). Choose the PyTorch build with an extra: `cu130` for an NVIDIA GPU with CUDA 13 (x86-64 or Arm), `cpu` otherwise.

```sh
uv sync --extra cu130                       # or --extra cpu
uv run pytest                               # CPU only, no downloads
uv run cra run configs/smoke.yaml           # CLIP ViT-B/32 on 32 COCO images
uv run cra report results/smoke
uv run cra benchmark configs/e*.yaml        # time PGD here and estimate each run
uv run cra finetune configs/finetune/fare4_l14.yaml
uv run scripts/make_figures.py              # redraw docs/figures from results/
```

`cra run` downloads MMEB metadata from Hugging Face and images from the COCO servers. It writes `rows.csv` and `run.json` to `results/<name>/`, saves after each model, and resumes if it is interrupted. `cra report` writes `summary.csv` and `summary.md`. The full set ran in about 30 hours on one DGX Spark.

## Method notes

- **Threat model.** The attacker edits the 224 x 224 image CLIP sees after its standard resize and center crop, with pixels in [0, 1]. The budget is L-infinity (1 to 8 intensity levels out of 255), or a square patch in E7. Attacks are white-box unless marked transfer.
- **Metrics.** Ties count against the true caption, so a defense cannot score well by collapsing embeddings. Intervals are a 95% percentile bootstrap over queries.
- **Attacks.** PGD and APGD run in pixel space from a random start and keep each image's best iterate, so more steps never report a weaker attack.
  - The cosine objectives (`away`, `toward`) move the image embedding relative to one caption.
  - The rank-aware objectives (`away_margin`, `toward_margin`) maximize the gap between the caption the attacker wants on top and its strongest competitor, which is what R@1 and hijack@1 count.
- **Defenses.** The adaptive JPEG attack runs real JPEG on the forward pass and an identity gradient on the backward pass (BPDA).
  - Fine-tuning follows FARE: PGD against the current weights at every step, and a loss that keeps adversarial embeddings near the original model's clean ones.
  - Training images come from COCO train2014 and evaluation images from val2014, and the loaders check that they do not overlap.
- **Precision.** Configs run in bf16: the encoders run in bfloat16, while inputs, gradients and scores stay float32. It was about 1.85x faster than tf32. On 192 queries the two agreed within one point at every budget.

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
