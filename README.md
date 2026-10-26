# clip-retrieval-attacks

Can an attacker hide an image from the searches it should match, or push it into searches it should not, by changing each pixel by a few intensity levels? And which defenses still work when the attacker knows they are there?

This repository studies those questions for CLIP image-to-text retrieval on the [MMEB](https://huggingface.co/datasets/TIGER-Lab/MMEB-eval) MSCOCO task. Every attack and defense is scored by retrieval accuracy over 1,000 candidate captions per image, with bootstrap confidence intervals. Defenses are tested against adaptive attacks, not only against attacks crafted for the undefended model.

**Status:** all experiments have run. Results are below, and the full tables are in [`results/`](results/).

This work began as a Duke course project with Alexander Oh. This repository is a rebuild by Sasank Garimella, with a corrected evaluation and new experiments.

## Threat model

- **Input.** The attacker changes the 224 x 224 image that CLIP receives after its standard resize and center crop. Pixels stay in [0, 1].
- **Budget.** L-infinity, at most 1, 2, 4 or 8 intensity levels out of 255 per pixel. E7 also tests a visible sticker: a square of the image that the attacker controls completely.
- **Goals.** *Hide* (untargeted): push the image away from its true caption. *Hijack* (targeted): pull the image toward a caption chosen by the attacker from its candidate list.
- **Knowledge.** White-box by default. For a defense, the attacker either ignores it (transfer) or attacks through it (adaptive).

## Experiments

| ID | Question | Config |
| --- | --- | --- |
| E1 | How much does an untargeted attack break retrieval on ViT-L/14? | `configs/e1_untargeted.yaml` |
| E2 | How often can an attacker make an image retrieve a chosen caption? | `configs/e2_targeted.yaml` |
| E4 | Do attacks crafted on standard CLIP also fool robust models the attacker never saw? | `configs/e4_transfer.yaml` |
| E5 | Do JPEG compression and adversarial fine-tuning survive adaptive attacks? | `configs/e5_jpeg.yaml`, `configs/e5_robust_checkpoints.yaml`, `configs/finetune/fare4_l14.yaml` then `configs/e5_finetuned.yaml` |
| E6 | Can a stronger attack break the robust models? | `configs/e6_pilot.yaml`, `configs/e6_strong_attacks.yaml` |
| E7 | Do the robust models survive the strongest standard attack, and attacks outside their threat model? | `configs/e7_fp32_check.yaml`, `configs/e7_autoattack_style.yaml`, `configs/e7_typographic.yaml`, `configs/e7_patch.yaml` |

## Results

Every run uses CLIP ViT-L/14 (OpenAI weights) and the same 1,000 MMEB MSCOCO queries, each ranked against its 1,000 candidate captions, in bf16 on one DGX Spark. Each `results/<experiment>/` folder holds `summary.md` with 95% bootstrap intervals, the raw per-query rows (`rows.csv.gz`) and `run.json` (config, commit, versions). Intervals are about ±3 points for R@1 near 0.5 and narrower near 0 or 1.

### E1 and E2: standard CLIP is easy to fool

White-box PGD, 20 steps. Without an attack, the target caption is never ranked first (hijack@1 = 0.000).

| budget (/255) | 0 | 1 | 2 | 4 | 8 |
| --- | --- | --- | --- | --- | --- |
| R@1 under the hide attack | 0.574 | 0.009 | 0.000 | 0.000 | 0.000 |
| hijack@1 under the hijack attack | 0.000 | 0.431 | 0.793 | 0.943 | 0.972 |

One intensity level per pixel is enough to hide almost every image. With 50 steps (E5), hijack@1 reaches 0.958 already at 2/255.

### E5: JPEG only stops attackers who ignore it

Hide attack, 50 steps, R@1. *Transfer* attacks the undefended model and then applies JPEG; *adaptive* attacks through JPEG with a straight-through gradient. Without a defense, R@1 is 0.000 at every budget.

| defense | clean | transfer 2/255 | transfer 4/255 | transfer 8/255 | adaptive 2/255 | adaptive 4/255 | adaptive 8/255 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| JPEG q75 | 0.568 | 0.482 | 0.363 | 0.178 | 0.040 | 0.001 | 0.000 |
| JPEG q50 | 0.559 | 0.516 | 0.479 | 0.372 | 0.102 | 0.014 | 0.000 |
| JPEG q30 | 0.578 | 0.536 | 0.523 | 0.445 | 0.200 | 0.054 | 0.002 |

Against transfer attacks, JPEG looks like a strong defense. Once the attacker accounts for it, it gives almost no protection at 4/255 and none at 8/255.

### E5: adversarial fine-tuning holds up, at a cost in clean accuracy

Each model is attacked white-box (50 steps). TeCoA and FARE are the published ViT-L/14 checkpoints trained at 4/255. *FARE (ours)* is trained here with `cra finetune`: 20,000 COCO train2014 images, 2 epochs, 1,250 steps, about 2.5 hours on the Spark. Its adversarial loss fell from 575 to 96 ([`train_log.csv`](results/finetune_fare4_l14/train_log.csv)).

| model | clean R@1 | hide R@1, 4/255 | hide R@1, 8/255 | hijack@1, 4/255 | hijack@1, 8/255 |
| --- | --- | --- | --- | --- | --- |
| CLIP | 0.574 | 0.000 | 0.000 | 0.989 | 0.996 |
| TeCoA | 0.416 | 0.246 | 0.074 | 0.002 | 0.025 |
| FARE | 0.495 | 0.252 | 0.051 | 0.002 | 0.038 |
| FARE (ours) | 0.453 | 0.140 | 0.020 | 0.006 | 0.103 |

- **Hijacking is nearly impossible** against the robust models, even at twice their training budget.
- **Hiding is not.** It still works against them at 8/255.
- **This attack understates the damage.** E6 repeats it with a stronger attack.
- **Clean accuracy drops by 8 to 16 points.**
- **Our FARE trails the published one** on every number. The published checkpoint was trained on ImageNet, with far more images than our 20,000.

### E4: attacks on standard CLIP do not transfer to robust models

Adversarial images are crafted against standard CLIP (20 steps) and then scored on each model.

| scored on | clean R@1 | hide R@1, 8/255 | hijack@1, 8/255 |
| --- | --- | --- | --- |
| CLIP (the attacked model) | 0.574 | 0.000 | 0.973 |
| TeCoA | 0.416 | 0.408 | 0.001 |
| FARE | 0.495 | 0.478 | 0.000 |
| FARE (ours) | 0.453 | 0.435 | 0.000 |

The same images that break standard CLIP move the robust models by at most 2 points, so an attacker needs the robust model's own weights.

### E6 and E7: a stronger attack moves the numbers, but stays far from breaking hijack robustness

E6 replaces E5's attack (50 PGD steps on the cosine objectives) with 100 APGD steps on the rank-aware objectives, on the same 1,000 queries. Each cell shows E5 → E6.

| model | hide R@1, 4/255 | hide R@1, 8/255 | hijack@1, 4/255 | hijack@1, 8/255 |
| --- | --- | --- | --- | --- |
| TeCoA | 0.246 → 0.182 | 0.074 → 0.040 | 0.002 → 0.005 | 0.025 → 0.065 |
| FARE | 0.252 → 0.175 | 0.051 → 0.026 | 0.002 → 0.006 | 0.038 → 0.085 |
| FARE (ours) | 0.140 → 0.099 | 0.020 → 0.007 | 0.006 → 0.012 | 0.103 → 0.186 |

- **The pilot (`e6_pilot`) attributes the gain to the objective, not the optimizer.** On published FARE at 4/255 (160 queries), APGD alone moved R@1 from 0.263 under E5's attack to 0.250. Adding the rank-aware objective took it to 0.150.
- **E7 adds nothing at 4/255.** It applies the attacks used in AutoAttack-style evaluations to the first 128 queries for TeCoA and FARE: 400 APGD steps, one targeted run toward each of the three closest wrong captions, and the targeted DLR loss. Every top-1 outcome is the same as E6 at 4/255. At 8/255 it fools at most 3 more of the 128 images.
- **bf16 does not weaken the attack.** A float32 rerun (`e7_fp32_check`) gives the same R@1 and hijack@1 outcomes as bf16 on the same queries.
- **So E6 is close to what an L-infinity attacker can do here.** Hijacking the published models stays at about 1% or less at their training budget of 4/255 and below 9% at 8/255, in line with the 0% that Schlarmann et al. (2024) report for a 10,000-step targeted attack at 4/255.

### E7: stickers break the robust models

The robust models are trained against small changes to every pixel. E7 gives the attacker a square of the image instead, at a fixed random place per image, and measures hijack@1.

*Typographic*: the target caption is written in the square as black text on white, with no optimization (1,000 queries).

| square side (share of image) | 32 px (2%) | 48 px (4.6%) | 64 px (8.2%) | 96 px (18.4%) |
| --- | --- | --- | --- | --- |
| CLIP | 0.024 | 0.271 | 0.556 | 0.729 |
| TeCoA | 0.001 | 0.012 | 0.206 | 0.582 |
| FARE | 0.004 | 0.193 | **0.633** | **0.829** |
| FARE (ours) | 0.001 | 0.113 | 0.473 | 0.755 |

*Adversarial patch*: the square is optimized freely, with 100 APGD steps on `toward_margin` (500 queries).

| patch side (share of image) | 16 px (0.5%) | 32 px (2%) | 48 px (4.6%) |
| --- | --- | --- | --- |
| CLIP | 0.410 | 0.912 | 0.992 |
| TeCoA | 0.012 | 0.118 | 0.344 |
| FARE | 0.042 | 0.336 | 0.670 |
| FARE (ours) | 0.040 | 0.382 | 0.738 |

- **Writing the target caption on the image hijacks FARE more often than standard CLIP:** 0.633 vs 0.556 at 64 px and 0.829 vs 0.729 at 96 px. The intervals do not overlap. We have not tested why. One hypothesis is that FARE, trained only to resist small pixel changes, relies even more on text it can read in the image.
- **TeCoA resists both kinds of sticker best,** but a 96 px caption still hijacks it 58% of the time.
- **An optimized patch covering under 5% of the image hijacks FARE 67% of the time,** against under 9% for the strongest L-infinity attack at 8/255.

## Quick start

The project uses [uv](https://docs.astral.sh/uv/). Pick the PyTorch build with an extra: `cu130` for an NVIDIA GPU (CUDA 13, x86-64 or Arm), `cpu` otherwise.

```sh
uv sync --extra cu130                       # or --extra cpu
uv run pytest                               # CPU only, no downloads
uv run cra run configs/smoke.yaml           # downloads CLIP ViT-B/32 and 32 COCO images
uv run cra report results/smoke
uv run cra benchmark configs/e*.yaml        # times PGD here and projects each run
uv run cra finetune configs/finetune/fare4_l14.yaml   # our own robust ViT-L/14 (E5)
```

`cra run` downloads the MMEB-eval metadata from Hugging Face and the images from the COCO servers, writes one row per query and setting to `results/<name>/rows.csv`, and writes the config, git commit and software versions to `results/<name>/run.json`. `cra report` turns the rows into `summary.csv` and `summary.md`.

`precision` picks the arithmetic: `tf32` (the default; TF32 matrix multiplies, float32 elsewhere), `bf16` (encoders in bfloat16 mixed precision; inputs, gradients, embeddings and scores stay float32) or `fp32`. The shipped configs use `bf16`, which ran about 1.85x faster on a DGX Spark. On 192 queries against ViT-L/14, bf16 and tf32 agreed to within one point of R@1 and hijack@1 at every budget, and on the R@1 outcome for 92-100% of individual queries.

## Metrics

- **Recall@k:** share of queries whose true caption ranks in the top k. Ties count against the true caption, so a defense cannot score well by collapsing all embeddings.
- **Hijack@k:** share of targeted attacks whose target caption reaches the top k.
- **Intervals:** 95% percentile bootstrap over queries.

## Implementation notes

- One preprocessing path (`cra.preprocess`) matches CLIP's inference transform exactly; a unit test checks it against `open_clip`.
- PGD runs in pixel space with a random start and returns, per image, the strongest iterate it found, so more steps can never report a weaker attack.
- Two kinds of objective. The cosine objectives (`away`, `toward`) move the image embedding away from the true caption or toward the target. The rank-aware objectives (`away_margin`, `toward_margin`) maximize the gap between the caption the attacker wants on top and the best competing caption, which is what Recall@1 and hijack@1 measure; this is the retrieval analogue of the margin losses of Carlini and Wagner (2017) and Croce and Hein (2020).
- `optimizer: apgd` replaces fixed-step PGD with APGD (Croce and Hein, 2020): momentum, a step size that starts at 2 x eps and halves when progress stalls, and restarts from the best point found.
- `threat: patch` and `threat: typographic` (`cra.patches`) replace the L-infinity budget with a square of the given side, placed at a fixed random position per query. The patch threat optimizes the square freely; the typographic threat writes the target caption into it, with no optimization. The robust models were trained against L-infinity perturbations only.
- The adaptive JPEG attack uses real JPEG on the forward pass and an identity gradient on the backward pass (BPDA; Athalye et al., 2018).
- Transfer attacks are computed once and scored against every defense, so a transfer row and the undefended row for the same query use the same adversarial image.
- Adversarial fine-tuning follows FARE (Schlarmann et al., 2024): PGD against the current weights at every step, and a loss that keeps adversarial embeddings close to the original model's clean ones. Training images are a seeded sample of COCO train2014, checked to be disjoint from the evaluation images.
- Evaluation images must come from COCO val2014 and training images from COCO train2014; the loaders raise an error otherwise.

## Layout

```
src/cra/
  preprocess.py   image loading on the model's input grid
  models.py       CLIP and robust CLIP checkpoints behind one interface
  attacks.py      L-infinity PGD and the hide and hijack objectives
  defenses.py     JPEG and its straight-through version
  data.py         MMEB tasks and COCO downloads, with split guards
  metrics.py      ranks, Recall@k, bootstrap intervals
  experiments.py  config schema and runner
  report.py       summaries from raw rows
  benchmark.py    PGD timing and run-time projections
  finetune.py     FARE adversarial fine-tuning
configs/          one YAML file per experiment; configs/finetune/ for training runs
tests/            CPU unit tests with a small stand-in model
```

## References

- Madry et al., *Towards Deep Learning Models Resistant to Adversarial Attacks*, ICLR 2018.
- Carlini and Wagner, *Towards Evaluating the Robustness of Neural Networks*, IEEE S&P 2017.
- Croce and Hein, *Reliable Evaluation of Adversarial Robustness with an Ensemble of Diverse Parameter-free Attacks* (APGD, AutoAttack), ICML 2020.
- Goh et al., *Multimodal Neurons in Artificial Neural Networks* (typographic attacks on CLIP), Distill 2021.
- Brown et al., *Adversarial Patch*, 2017.
- Athalye, Carlini and Wagner, *Obfuscated Gradients Give a False Sense of Security*, ICML 2018.
- Carlini et al., *On Evaluating Adversarial Robustness*, 2019.
- Mao et al., *Understanding Zero-Shot Adversarial Robustness for Large-Scale Models* (TeCoA), ICLR 2023.
- Schlarmann et al., *Robust CLIP: Unsupervised Adversarial Fine-Tuning of Vision Embeddings for Robust Large Vision-Language Models* (FARE), ICML 2024.
- Jiang et al., *VLM2Vec: Training Vision-Language Models for Massive Multimodal Embedding Tasks* (MMEB), 2024.
