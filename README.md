# clip-retrieval-attacks

Can an attacker hide an image from the searches it should match, or push it into searches it should not, by changing each pixel by a few intensity levels? And which defenses still work when the attacker knows they are there?

This repository studies those questions for CLIP image-to-text retrieval on the [MMEB](https://huggingface.co/datasets/TIGER-Lab/MMEB-eval) MSCOCO task. Every attack and defense is scored by retrieval accuracy over 1,000 candidate captions per image, with bootstrap confidence intervals. Defenses are tested against adaptive attacks, not only against attacks crafted for the undefended model.

**Status:** the code is in place and unit-tested. No results are reported yet; they will be added as each experiment runs.

This work began as a Duke course project with Alexander Oh. This repository is a rebuild by Sasank Garimella, with a corrected evaluation and new experiments.

## Threat model

- **Input.** The attacker changes the 224 x 224 image that CLIP receives after its standard resize and center crop. Pixels stay in [0, 1].
- **Budget.** L-infinity, at most 1, 2, 4 or 8 intensity levels out of 255 per pixel.
- **Goals.** *Hide* (untargeted): push the image away from its true caption. *Hijack* (targeted): pull the image toward a caption chosen by the attacker from its candidate list.
- **Knowledge.** White-box by default. For a defense, the attacker either ignores it (transfer) or attacks through it (adaptive).

## Experiments

| ID | Question | Config |
| --- | --- | --- |
| E1 | How much does an untargeted attack break retrieval on ViT-L/14? | `configs/e1_untargeted.yaml` |
| E2 | How often can an attacker make an image retrieve a chosen caption? | `configs/e2_targeted.yaml` |
| E3 | Are larger CLIP models harder to attack at the same budget? | `configs/e3_model_size.yaml` (B/32, B/16) with the L/14 rows of E1 and E2 |
| E4 | Do attacks crafted on one model transfer to others, including robust ones? | `configs/e4_transfer.yaml` |
| E5 | Do JPEG compression and adversarial fine-tuning survive adaptive attacks? | `configs/e5_jpeg.yaml`, `configs/e5_robust_checkpoints.yaml`, `configs/finetune/fare4_l14.yaml` then `configs/e5_finetuned.yaml` |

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
- Athalye, Carlini and Wagner, *Obfuscated Gradients Give a False Sense of Security*, ICML 2018.
- Carlini et al., *On Evaluating Adversarial Robustness*, 2019.
- Mao et al., *Understanding Zero-Shot Adversarial Robustness for Large-Scale Models* (TeCoA), ICLR 2023.
- Schlarmann et al., *Robust CLIP: Unsupervised Adversarial Fine-Tuning of Vision Embeddings for Robust Large Vision-Language Models* (FARE), ICML 2024.
- Jiang et al., *VLM2Vec: Training Vision-Language Models for Massive Multimodal Embedding Tasks* (MMEB), 2024.
