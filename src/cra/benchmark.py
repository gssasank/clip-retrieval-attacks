"""Time PGD on the current machine and project how long each experiment config will take."""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence

import torch

from cra import attacks
from cra.experiments import ExperimentConfig, apply_precision, resolve_device
from cra.models import EmbeddingModel, load_model


def seconds_per_image_step(
    model: EmbeddingModel, batch_size: int, steps: int = 5, image_size: int = 224
) -> float:
    """Wall-clock seconds for one PGD step on one image, measured after a warm-up run."""
    device = model.device
    images = torch.rand(batch_size, 3, image_size, image_size, device=device)
    with torch.no_grad():
        target = model.encode_image(images[:1]).expand(batch_size, -1)
    objective = attacks.away_from(target)

    def attack(n_steps: int) -> None:
        attacks.pgd_linf(model.encode_image, images, objective, 8 / 255, 2 / 255, n_steps)

    attack(1)
    if device.type == "cuda":
        torch.cuda.synchronize()
    start = time.perf_counter()
    attack(steps)
    if device.type == "cuda":
        torch.cuda.synchronize()
    return (time.perf_counter() - start) / (batch_size * steps)


def estimate_hours(cfg: ExperimentConfig, seconds: dict[str, float]) -> float:
    """Attack time for `cfg`, given seconds per image-step for each of its models."""
    per_model = cfg.n_queries * cfg.attacks_per_query() * cfg.steps
    return sum(per_model * seconds[m] for m in cfg.models) / 3600


def benchmark(
    configs: Sequence[ExperimentConfig],
    model_loader: Callable[[str, torch.device], EmbeddingModel] = load_model,
    steps: int = 5,
) -> list[str]:
    """Measure every (model, precision, batch size) the configs use; return report lines."""
    measured: dict[tuple[str, str, int], float] = {}
    lines = []
    for cfg in configs:
        device = resolve_device(cfg.device)
        for name in cfg.models:
            key = (name, cfg.precision, cfg.batch_size)
            if key in measured:
                continue
            model = model_loader(name, device)
            apply_precision(model, cfg.precision)
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats()
            measured[key] = seconds_per_image_step(model, cfg.batch_size, steps)
            peak = torch.cuda.max_memory_allocated() / 2**30 if device.type == "cuda" else 0.0
            lines.append(
                f"{name} {cfg.precision} batch {cfg.batch_size}: "
                f"{measured[key] * 1000:.2f} ms per image-step, peak GPU memory {peak:.1f} GiB"
            )
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()
    total = 0.0
    for cfg in configs:
        seconds = {m: measured[(m, cfg.precision, cfg.batch_size)] for m in cfg.models}
        hours = estimate_hours(cfg, seconds)
        total += hours
        lines.append(f"{cfg.name}: about {hours:.1f} h of attack time")
    lines.append(f"total: about {total:.1f} h (JPEG encoding and data loading not included)")
    return lines
