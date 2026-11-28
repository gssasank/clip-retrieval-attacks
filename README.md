# CLIP Retrieval Attacks

Adversarial evaluation of CLIP ViT-L/14 image-to-text retrieval across standard and adversarially fine-tuned checkpoints, with a companion write-up at [gssasank.com/projects/breaking-robust-clip](https://gssasank.com/projects/breaking-robust-clip/). Each query scores one image against 1,000 candidate captions from the [MMEB](https://huggingface.co/datasets/TIGER-Lab/MMEB-eval) MSCOCO val2014 task. An attacker either *hides* the image from its labeled caption (lowering Recall@1) or *hijacks* it to rank a fixed random distractor caption first (raising hijack@1).

I compare standard OpenAI CLIP ViT-L/14 against three 4/255 adversarially fine-tuned checkpoints: the TeCoA checkpoint published by Schlarmann et al. using Mao et al.'s method, published FARE, and a local FARE checkpoint fine-tuned on 20,000 COCO train2014 images.

- On standard CLIP, 20-step PGD at 1/255 drops Recall@1 from 57.4% to 0.9%, and 50-step targeted PGD at 8/255 reaches 99.6% hijack@1.
- JPEG compression largely holds against non-adaptive attacks, but collapses under BPDA (at quality 30 and 4/255, Recall@1 falls from 52.3% to 5.4%).
- Adversarially fine-tuned checkpoints resist targeted pixel hijacking (6.5% to 18.6% at 8/255) and block transfer from standard CLIP (at most 0.1%), at an 8 to 16 point clean Recall@1 cost, while untargeted hiding still breaks them (2.6% FARE, 4.0% TeCoA, and 0.7% local FARE Recall@1 at 8/255).
- A zero-optimization 64×64-pixel square (8.2% of the image) of black-on-white target text hijacks published FARE more often than standard CLIP (63.3% vs 55.6%; paired difference +7.7 pp, 95% CI [4.9, 10.5]), including on the 431 images both models get right when clean (62.9% vs 53.4%, exact McNemar p = 2.5e-5). TeCoA holds at 20.6%.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/hijack-dark.png">
  <img alt="Hijack success with 95% bootstrap bands against pixel budget and against text-square size, for CLIP, FARE, TeCoA and our FARE" src="docs/figures/hijack.png">
</picture>

The initial course version at Duke was joint work with Alexander Oh. I rebuilt the evaluation harness, adaptive attacks, COCO FARE fine-tuning, and localized-square experiments for this repository.

## Results

All tables cover 1,000 queries unless noted. Each `results/<experiment>/` folder holds `summary.md` and `summary.csv` (95% bootstrap intervals), compressed per-query rows (`rows.csv.gz`), and `run.json` (config, commit, and Python/PyTorch versions).

**E1 and E2** attack standard CLIP with 20-step white-box PGD (cosine objectives).

| budget (/255) | 0 | 1 | 2 | 4 | 8 |
| --- | --- | --- | --- | --- | --- |
| R@1 under hiding | 0.574 | 0.009 | 0.000 | 0.000 | 0.000 |
| hijack@1 | 0.000 | 0.431 | 0.793 | 0.943 | 0.972 |

**E5 (JPEG)** tests JPEG pre-processing against 50-step hide PGD (reporting Recall@1). Non-adaptive attacks ignore JPEG; adaptive attacks run real JPEG forward and pass an identity gradient backward (BPDA). Without JPEG, R@1 is 0.000 at every nonzero budget.

| defense | clean | non-adaptive 2 | non-adaptive 4 | non-adaptive 8 | adaptive 2 | adaptive 4 | adaptive 8 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| JPEG q75 | 0.568 | 0.482 | 0.363 | 0.178 | 0.040 | 0.001 | 0.000 |
| JPEG q50 | 0.559 | 0.516 | 0.479 | 0.372 | 0.102 | 0.014 | 0.000 |
| JPEG q30 | 0.578 | 0.536 | 0.523 | 0.445 | 0.200 | 0.054 | 0.002 |

**E6** attacks the fine-tuned models white-box with 100-step APGD on rank-aware margin objectives (CLIP row uses E5's 50-step cosine PGD, which already saturates it; earlier 50-step cosine PGD results on the robust models remain in `results/e5_robust_checkpoints` and `results/e5_finetuned`).

| model | clean R@1 | hide R@1, 4/255 | hide R@1, 8/255 | hijack@1, 4/255 | hijack@1, 8/255 |
| --- | --- | --- | --- | --- | --- |
| CLIP | 0.574 | 0.000 | 0.000 | 0.989 | 0.996 |
| TeCoA | 0.416 | 0.182 | 0.040 | 0.005 | 0.065 |
| FARE | 0.495 | 0.175 | 0.026 | 0.006 | 0.085 |
| FARE (ours) | 0.453 | 0.099 | 0.007 | 0.012 | 0.186 |

Three diagnostic checks bound these runs:
- **Loss ablation (`e6_pilot`, 160 queries at 4/255, APGD held fixed):** switching from cosine loss to rank-aware margin loss raised FARE hide failures from 120/160 to 136/160 (exact McNemar p = 3.1e-5).
- **AutoAttack-inspired check (`e7_autoattack_style`, 128 queries, 400 APGD steps, 3-target hide + targeted DLR on published FARE and TeCoA):** matched E6's binary top-1 outcomes at 4/255; at 8/255 on FARE, DLR found 1 hijack E6 missed while missing 4 that E6 found (union 13/128 vs E6's 12/128).
- **Float32 check (`e7_fp32_check`, 64 queries on published FARE at clean and 4/255):** matched attacked binary top-1 outcomes (2/64 targeted hits in both), while clean Recall@1 moved from 34/64 to 35/64 and 52/64 attacked target ranks shifted.

Local FARE was fine-tuned on 20,000 COCO train2014 images for 2 epochs (1,250 steps, 2.33 hours, [log](results/finetune_fare4_l14/train_log.csv)); published FARE was trained on ImageNet with roughly 60x as many images and different optimizer hyperparameters.

**E4 (Transfer)** crafts 20-step PGD images at 8/255 on standard CLIP and scores them on every checkpoint.

| scored on | clean R@1 | hide R@1 | hijack@1 |
| --- | --- | --- | --- |
| CLIP | 0.574 | 0.000 | 0.973 |
| TeCoA | 0.416 | 0.408 | 0.001 |
| FARE | 0.495 | 0.478 | 0.000 |
| FARE (ours) | 0.453 | 0.435 | 0.000 |

**E7 (Localized squares)** replaces the L-infinity budget with an unconstrained square placed at a fixed random position per query and size (reporting hijack@1). Typographic squares render the target caption as black text on white with no optimization (1,000 queries); optimized patches run 100-step rank-aware APGD (500 queries).

| typographic, square side | 32 px (2.0%)* | 48 px (4.6%) | 64 px (8.2%) | 96 px (18.4%) |
| --- | --- | --- | --- | --- |
| CLIP | 0.024 | 0.271 | 0.556 | 0.729 |
| TeCoA | 0.001 | 0.012 | 0.206 | 0.582 |
| FARE | 0.004 | 0.193 | 0.633 | 0.829 |
| FARE (ours) | 0.001 | 0.113 | 0.473 | 0.755 |

\*At 32 px, rendered text overflows the box and clips glyphs on 835/1,000 queries (12 at 48 px, 1 at 64 px, and 0 at 96 px). Position and font fit also vary across square sizes.

Paired FARE minus CLIP differences (20,000 query bootstrap resamples): -7.8 pp [-10.5, -5.0] at 48 px, +7.7 pp [4.9, 10.5] at 64 px, and +10.0 pp [7.6, 12.4] at 96 px. Restricted to the 431 queries both models get right when clean, FARE minus CLIP is +9.5 pp at 64 px (67 FARE-only vs 26 CLIP-only) and +11.1 pp at 96 px.

| optimized patch, side | 16 px (0.5%) | 32 px (2.0%) | 48 px (4.6%) |
| --- | --- | --- | --- |
| CLIP | 0.410 | 0.912 | 0.992 |
| TeCoA | 0.012 | 0.118 | 0.344 |
| FARE | 0.042 | 0.336 | 0.670 |
| FARE (ours) | 0.040 | 0.382 | 0.738 |

At 48 px on the shared 500 queries, 17 published-FARE queries hijacked by plain written text were missed by the 100-step optimized patch in the same square.

## Experiments

| ID | Question | Configs |
| --- | --- | --- |
| E1 | How far does an untargeted pixel attack degrade retrieval? | `e1_untargeted` |
| E2 | How often can a pixel attack force a chosen caption? | `e2_targeted` |
| E4 | Do attacks crafted on standard CLIP transfer to robust checkpoints? | `e4_transfer` |
| E5 | Do JPEG and adversarial fine-tuning survive adaptive attacks? | `e5_jpeg`, `e5_robust_checkpoints`, `finetune/fare4_l14`, `e5_finetuned` |
| E6 | How much do rank-aware margin objectives strengthen attacks on robust models? | `e6_pilot`, `e6_strong_attacks` |
| E7 | Do stronger L-infinity checks change E6, and do localized squares break robust models? | `e7_fp32_check`, `e7_autoattack_style`, `e7_typographic`, `e7_patch` |

E3 was originally a model-size sweep and was dropped.

## Running it

The project uses [uv](https://docs.astral.sh/uv/). Choose the PyTorch build with an extra: `cu130` for CUDA 13 (x86-64 or Arm) or `cpu` otherwise.

```sh
uv sync --extra cu130                       # or --extra cpu
uv run pytest                               # CPU only, no downloads
uv run cra run configs/smoke.yaml           # CLIP ViT-B/32 on 32 COCO images
uv run cra report results/e7_typographic    # reads rows.csv or rows.csv.gz
uv run cra benchmark configs/e*.yaml        # time PGD locally and estimate run time
uv run cra finetune configs/finetune/fare4_l14.yaml
uv run scripts/make_figures.py              # redraw docs/figures from results/
```

`cra run` fetches MMEB metadata from Hugging Face and COCO images over HTTPS, writing `rows.csv` and `run.json` to `results/<name>/` and checkpointing after each model. Committed runs compress `rows.csv` to `rows.csv.gz`, and `cra report` reads either format. The full suite took about 30 hours on one NVIDIA DGX Spark.

## Method notes

- **Threat model.** Edits apply to the 224 x 224 image CLIP receives after standard resize and center crop, clamped to [0, 1], within an L-infinity budget of 1 to 8/255 or a square mask in E7.
- **Metrics.** Ties count against the true caption so a collapsed encoder cannot score well. Intervals are 95% percentile bootstraps over queries.
- **Attacks.** PGD and APGD run in pixel space from random starts and track the best objective iterate seen along the trajectory. `away_margin` and `toward_margin` optimize the margin against the strongest competing caption in the 1,000-caption pool.
- **Defenses.** Adaptive JPEG runs real JPEG forward and an identity gradient backward (BPDA). Local FARE fine-tuning uses inner PGD on current weights with an unnormalized squared L2 embedding loss against frozen clean CLIP. Training images come from COCO train2014 and evaluation images from val2014, verified disjoint by filename.
- **Precision.** GPU runs compute encoder forward/backward in bfloat16 with inputs, gradients, and scores in float32 (with TF32 matmul enabled under bf16). CPU backends without bf16 backward support fall back cleanly to float32.

## Limitations

- Single backbone (CLIP ViT-L/14), single dataset (1,000 MMEB MSCOCO queries), and image-only attacks with the text encoder frozen.
- Saved rows log `clean_true_sim` and `adv_true_sim`, not `target_sim`. Separating visual occlusion from text-specific boosting on the typographic reversal requires a forward-only control comparing target text against blank-square and unrelated-text overlays.
- The local COCO FARE checkpoint weights are not committed (they are reproducible via `cra finetune configs/finetune/fare4_l14.yaml`).

## Layout

```
src/cra/
  preprocess.py   image loading on the model's 224 x 224 grid
  models.py       CLIP and robust checkpoints behind one interface
  attacks.py      PGD, APGD, and cosine / margin / DLR objectives
  patches.py      patch and typographic threat models
  defenses.py     JPEG and straight-through BPDA wrapper
  data.py         MMEB tasks and HTTPS COCO download with split and path guards
  metrics.py      ranks, Recall@k, bootstrap intervals
  experiments.py  config schema and resumable runner
  report.py       summaries from rows.csv or rows.csv.gz
  benchmark.py    PGD timing and run-time estimates
  finetune.py     FARE adversarial fine-tuning
configs/          one YAML file per experiment
scripts/          headline figures and worked-example export
tests/            CPU tests with a small stand-in model
```

## License and photo attribution

Code in this repository is licensed under the [MIT License](LICENSE).

The worked example images in `results/examples/38/` are derived from COCO val2014 image 472795, ["Holy Cow"](https://www.flickr.com/photos/tracyhunter/439823298/) by Tracy Hunter, licensed under [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) (center-cropped to 224 x 224 with adversarial noise, patches, or text overlays added). COCO 2014 captions are licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) (COCO Consortium).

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
- Jiang et al., *VLM2Vec: Training Vision-Language Models for Massive Multimodal Embedding Tasks* (MMEB), ICLR 2025.
