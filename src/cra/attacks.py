"""L-infinity PGD in pixel space, with objectives for hiding and hijacking images.

An objective maps image embeddings [B, D] to a per-example loss [B] that the attacker
maximizes. `embed` maps pixels in [0, 1] to embeddings; passing a defended pipeline here
(for example JPEG with a straight-through gradient) gives an adaptive attack.
"""

from __future__ import annotations

from collections.abc import Callable

import torch

Embed = Callable[[torch.Tensor], torch.Tensor]
Objective = Callable[[torch.Tensor], torch.Tensor]


def away_from(text_embeddings: torch.Tensor) -> Objective:
    """Untargeted: lower each image's cosine similarity to its own caption."""
    return lambda image_embeddings: -(image_embeddings * text_embeddings).sum(dim=-1)


def toward(text_embeddings: torch.Tensor) -> Objective:
    """Targeted: raise each image's cosine similarity to an attacker-chosen caption."""
    return lambda image_embeddings: (image_embeddings * text_embeddings).sum(dim=-1)


def pgd_linf(
    embed: Embed,
    images: torch.Tensor,
    objective: Objective,
    eps: float,
    step_size: float,
    steps: int,
    random_start: bool = True,
    eot_samples: int = 1,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Maximize `objective` within an L-infinity ball of radius `eps` around `images`.

    Returns, per example, the iterate with the highest objective seen (including the
    starting point), so a longer run can never report a weaker attack than a shorter one.
    `eot_samples` > 1 averages gradients over repeated forward passes, for randomized
    defenses.
    """
    x0 = images.detach()
    if eps == 0 or steps == 0:
        return x0.clone()

    if random_start:
        noise = torch.rand(x0.shape, generator=generator, device=x0.device, dtype=x0.dtype)
        x = (x0 + (2 * noise - 1) * eps).clamp(0, 1)
    else:
        x = x0.clone()

    best = x.clone()
    best_loss = torch.full((x0.shape[0],), -torch.inf, device=x0.device)

    for step in range(steps + 1):
        x.requires_grad_(True)
        losses = torch.stack([objective(embed(x)) for _ in range(eot_samples)]).mean(dim=0)
        with torch.no_grad():
            improved = losses > best_loss
            best[improved] = x.detach()[improved]
            best_loss = torch.where(improved, losses.detach(), best_loss)
        if step == steps:  # the last pass only scores the final iterate
            break
        (grad,) = torch.autograd.grad(losses.sum(), x)
        with torch.no_grad():
            x = x + step_size * grad.sign()
            x = torch.clamp(torch.minimum(torch.maximum(x, x0 - eps), x0 + eps), 0, 1)

    return best.detach()
