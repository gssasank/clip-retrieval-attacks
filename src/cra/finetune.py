"""Adversarial fine-tuning of CLIP's image encoder with FARE (Schlarmann et al., ICML 2024).

FARE keeps the text encoder fixed and trains the image encoder so that the embedding of
an adversarial image stays close to the original model's embedding of the clean image:

    min_theta  E_x  max_{||d||_inf <= eps}  || f_theta(x + d) - f_orig(x) ||^2

The inner maximization is PGD run on the current weights at every step, so the model is
always trained against attacks on itself, not against a fixed set made in advance.
"""

from __future__ import annotations

import csv
import json
import math
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import yaml

from cra import attacks
from cra.data import coco_train_images, download_coco_images, load_mmeb_i2t, require_disjoint
from cra.experiments import PRECISIONS, apply_precision, resolve_device
from cra.models import MODELS, EmbeddingModel, load_model
from cra.preprocess import load_batch


@dataclass(frozen=True)
class FinetuneConfig:
    name: str
    output: str  # model name in cra.models.MODELS whose visual_checkpoint this run writes
    base_model: str = "clip-l14"
    eps: int = 4  # L-infinity radius in units of 1/255
    attack_steps: int = 10
    step_size_ratio: float = 0.25
    n_train_images: int = 20000
    epochs: int = 2
    batch_size: int = 32
    lr: float = 1e-5
    weight_decay: float = 1e-4
    warmup_fraction: float = 0.05
    checkpoint_every: int = 200  # optimizer steps
    seed: int = 0
    image_root: str = "data/images"
    annotations_dir: str = "data/annotations"
    eval_task: str = "MSCOCO_i2t"  # training images must not overlap this task's images
    device: str = "auto"
    precision: str = "tf32"

    def __post_init__(self) -> None:
        if self.output not in MODELS or MODELS[self.output].visual_checkpoint is None:
            raise ValueError(f"{self.output!r} must be a model in MODELS with a visual_checkpoint")
        if self.precision not in PRECISIONS:
            raise ValueError(f"Unknown precision {self.precision!r}; choose from {PRECISIONS}")

    @classmethod
    def from_yaml(cls, path: str | Path) -> FinetuneConfig:
        return cls(**yaml.safe_load(Path(path).read_text()))

    @property
    def checkpoint_path(self) -> Path:
        return Path(MODELS[self.output].visual_checkpoint)


def fare_loss(student: torch.Tensor, teacher: torch.Tensor) -> torch.Tensor:
    """Per-example squared L2 distance between unnormalized embeddings."""
    return ((student - teacher) ** 2).sum(dim=-1)


def learning_rate(step: int, total: int, peak: float, warmup_fraction: float) -> float:
    """Linear warm-up, then cosine decay to zero."""
    warmup = max(1, int(total * warmup_fraction))
    if step < warmup:
        return peak * (step + 1) / warmup
    progress = (step - warmup) / max(1, total - warmup)
    return peak * 0.5 * (1 + math.cos(math.pi * progress))


def train_fare(
    student: EmbeddingModel,
    teacher: EmbeddingModel,
    image_paths: Sequence[str],
    cfg: FinetuneConfig,
    out_dir: Path,
) -> Path:
    """Fine-tune `student`'s image encoder in place; return the saved visual weights path.

    Saves a resumable state every `cfg.checkpoint_every` steps, so rerunning the same
    config continues where it stopped.
    """
    device = student.device
    params = list(student.image_encoder.parameters())
    optimizer = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    steps_per_epoch = len(image_paths) // cfg.batch_size
    total_steps = steps_per_epoch * cfg.epochs
    eps = cfg.eps / 255

    state_path = out_dir / "state.pt"
    step = 0
    if state_path.exists():
        state = torch.load(state_path, map_location=device, weights_only=True)
        student.image_encoder.load_state_dict(state["image_encoder"])
        optimizer.load_state_dict(state["optimizer"])
        step = state["step"]

    log_path = out_dir / "train_log.csv"
    new_log = not log_path.exists()
    log = open(log_path, "a", newline="")
    writer = csv.writer(log)
    if new_log:
        writer.writerow(["step", "epoch", "lr", "adv_loss", "seconds"])

    def save_state() -> None:
        partial = state_path.with_name("state.pt.part")
        torch.save(
            {
                "image_encoder": student.image_encoder.state_dict(),
                "optimizer": optimizer.state_dict(),
                "step": step,
            },
            partial,
        )
        partial.replace(state_path)

    try:
        while step < total_steps:
            epoch, index = divmod(step, steps_per_epoch)
            order = np.random.default_rng([cfg.seed, epoch]).permutation(len(image_paths))
            batch_ids = order[index * cfg.batch_size : (index + 1) * cfg.batch_size]
            start = time.perf_counter()
            images = load_batch(
                [Path(cfg.image_root) / image_paths[i] for i in sorted(batch_ids)]
            ).to(device)
            with torch.no_grad():
                target = teacher.encode_image(images, normalize=False)

            def embed(pixels: torch.Tensor) -> torch.Tensor:
                return student.encode_image(pixels, normalize=False)

            generator = torch.Generator(device=device).manual_seed(cfg.seed * 7919 + step)
            student.image_encoder.requires_grad_(False)  # the attack needs pixel gradients only
            adversarial = attacks.pgd_linf(
                embed,
                images,
                lambda e, target=target: fare_loss(e, target),
                eps=eps,
                step_size=cfg.step_size_ratio * eps,
                steps=cfg.attack_steps,
                generator=generator,
            )
            student.image_encoder.requires_grad_(True)
            lr = learning_rate(step, total_steps, cfg.lr, cfg.warmup_fraction)
            for group in optimizer.param_groups:
                group["lr"] = lr
            loss = fare_loss(embed(adversarial), target).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            step += 1
            seconds = time.perf_counter() - start
            writer.writerow([step, epoch, f"{lr:.3e}", f"{loss.item():.5f}", f"{seconds:.2f}"])
            if step % cfg.checkpoint_every == 0 or step == total_steps:
                log.flush()
                save_state()
    finally:
        log.close()

    student.image_encoder.requires_grad_(False)
    checkpoint = cfg.checkpoint_path
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    # The open_clip wrapper keeps the vision tower in `.visual`, which is what load_model reads.
    visual = getattr(student.image_encoder, "visual", student.image_encoder)
    torch.save(visual.state_dict(), checkpoint)
    return checkpoint


def finetune(
    cfg: FinetuneConfig,
    model_loader: Callable[[str, torch.device], EmbeddingModel] = load_model,
    image_paths: Sequence[str] | None = None,
    eval_paths: Sequence[str] | None = None,
    download: bool = True,
) -> Path:
    """Sample training images, check they are disjoint from evaluation, and train."""
    torch.manual_seed(cfg.seed)
    device = resolve_device(cfg.device)
    if image_paths is None:
        image_paths = coco_train_images(cfg.n_train_images, cfg.seed, cfg.annotations_dir)
    if eval_paths is None:
        eval_paths = [q.image_path for q in load_mmeb_i2t(cfg.eval_task)]
    require_disjoint(image_paths, eval_paths)
    if download:
        failed = download_coco_images(image_paths, cfg.image_root)
        if failed:
            raise RuntimeError(f"{len(failed)} images failed to download, e.g. {failed[0]}")

    out_dir = cfg.checkpoint_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    config_path = out_dir / "finetune.json"
    saved = json.loads(config_path.read_text()) if config_path.exists() else None
    if saved is not None and saved["config"] != json.loads(json.dumps(asdict(cfg))):
        raise RuntimeError(f"{out_dir} holds a run with a different config; move it first")
    config_path.write_text(
        json.dumps({"config": asdict(cfg), "train_images": list(image_paths)}, indent=2)
    )

    teacher = model_loader(cfg.base_model, device)
    student = model_loader(cfg.base_model, device)
    apply_precision(teacher, cfg.precision)
    apply_precision(student, cfg.precision)
    return train_fare(student, teacher, image_paths, cfg, out_dir)
