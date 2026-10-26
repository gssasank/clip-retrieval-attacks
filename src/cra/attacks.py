"""L-infinity attacks in pixel space, with objectives for hiding and hijacking images.

An objective maps image embeddings [B, D] to a per-example loss [B] that the attacker
maximizes. `embed` maps pixels in [0, 1] to embeddings; passing a defended pipeline here
(for example JPEG with a straight-through gradient) gives an adaptive attack.

Two optimizers are available: PGD with a fixed step size (Madry et al., 2018), and APGD
(Croce and Hein, 2020), which adds momentum and halves the step size when progress stalls.
"""

from __future__ import annotations

import math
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


def _candidate_scores(image_embeddings: torch.Tensor, candidates: torch.Tensor) -> torch.Tensor:
    return torch.einsum("bd,bcd->bc", image_embeddings, candidates)


def away_margin(candidates: torch.Tensor, positive: torch.Tensor) -> Objective:
    """Untargeted, rank-aware: the best wrong caption's similarity minus the true caption's.

    `candidates` is [B, C, D] and `positive` [B]. The loss is positive exactly when the true
    caption no longer ranks first, so the attack spends its budget on the ranking that
    Recall@1 measures instead of on lowering one similarity as far as it will go.
    """
    is_positive = torch.nn.functional.one_hot(positive, candidates.shape[1]).bool()

    def objective(image_embeddings: torch.Tensor) -> torch.Tensor:
        scores = _candidate_scores(image_embeddings, candidates)
        best_wrong = scores.masked_fill(is_positive, -torch.inf).amax(dim=1)
        return best_wrong - scores.gather(1, positive.view(-1, 1)).squeeze(1)

    return objective


def toward_margin(candidates: torch.Tensor, target: torch.Tensor) -> Objective:
    """Targeted, rank-aware: the target caption's similarity minus the best other caption's.

    Positive exactly when the target ranks first among the candidates.
    """
    is_target = torch.nn.functional.one_hot(target, candidates.shape[1]).bool()

    def objective(image_embeddings: torch.Tensor) -> torch.Tensor:
        scores = _candidate_scores(image_embeddings, candidates)
        best_other = scores.masked_fill(is_target, -torch.inf).amax(dim=1)
        return scores.gather(1, target.view(-1, 1)).squeeze(1) - best_other

    return objective


def _dlr_scale(scores: torch.Tensor) -> torch.Tensor:
    """DLR denominator: the top score minus the mean of the third and fourth highest."""
    top = scores.topk(4, dim=1).values
    return (top[:, 0] - (top[:, 2] + top[:, 3]) / 2).clamp_min(1e-12)


def toward_dlr(candidates: torch.Tensor, target: torch.Tensor) -> Objective:
    """Targeted DLR loss (Croce and Hein, 2020): `toward_margin` over the spread of top scores.

    Robust encoders squeeze all caption similarities into a narrow band; dividing by the
    spread of the top scores is how AutoAttack's APGD-T keeps its steps meaningful there.
    Same sign as `toward_margin`, so it is positive exactly when the target ranks first.
    """
    margin = toward_margin(candidates, target)
    return lambda image_embeddings: (
        margin(image_embeddings) / _dlr_scale(_candidate_scores(image_embeddings, candidates))
    )


def away_via(candidates: torch.Tensor, positive: torch.Tensor, wrong: torch.Tensor) -> Objective:
    """Untargeted through one chosen wrong caption: its similarity minus the true caption's,
    DLR-scaled. Running this for several wrong captions and keeping the strongest result is
    AutoAttack's APGD-T applied to retrieval.
    """

    def objective(image_embeddings: torch.Tensor) -> torch.Tensor:
        scores = _candidate_scores(image_embeddings, candidates)
        gap = scores.gather(1, wrong.view(-1, 1)) - scores.gather(1, positive.view(-1, 1))
        return gap.squeeze(1) / _dlr_scale(scores)

    return objective


def _random_start(
    x0: torch.Tensor, eps: float, random_start: bool, generator: torch.Generator | None
) -> torch.Tensor:
    if not random_start:
        return x0.clone()
    noise = torch.rand(x0.shape, generator=generator, device=x0.device, dtype=x0.dtype)
    return (x0 + (2 * noise - 1) * eps).clamp(0, 1)


def _project(x: torch.Tensor, x0: torch.Tensor, eps: float) -> torch.Tensor:
    return torch.clamp(torch.minimum(torch.maximum(x, x0 - eps), x0 + eps), 0, 1)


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

    x = _random_start(x0, eps, random_start, generator)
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
            x = _project(x + step_size * grad.sign(), x0, eps)

    return best.detach()


def apgd_checkpoints(steps: int) -> set[int]:
    """Iterations at which APGD decides whether to halve its step size (Croce and Hein, 2020)."""
    fractions = [0.0, 0.22]
    while fractions[-1] < 1:
        fractions.append(fractions[-1] + max(fractions[-1] - fractions[-2] - 0.03, 0.06))
    iterations = {math.ceil(round(f * steps, 6)) for f in fractions[1:]}  # round off float noise
    return {i for i in iterations if i < steps}


def apgd_linf(
    embed: Embed,
    images: torch.Tensor,
    objective: Objective,
    eps: float,
    steps: int,
    random_start: bool = True,
    generator: torch.Generator | None = None,
    momentum: float = 0.75,
    rho: float = 0.75,
) -> torch.Tensor:
    """APGD: maximize `objective` within an L-infinity ball of radius `eps` around `images`.

    Starts with step size 2 * eps and halves it, per example, at each checkpoint where fewer
    than `rho` of the steps since the last checkpoint improved the loss, or where the best
    loss has not moved and the step was not just halved. After a halving, the example
    restarts from its best point. Uses `steps` + 1 forward and backward passes, like
    `pgd_linf`, and returns the best iterate seen per example.
    """
    x0 = images.detach()
    if eps == 0 or steps == 0:
        return x0.clone()

    def loss_and_grad(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = x.detach().requires_grad_(True)
        loss = objective(embed(x))
        (grad,) = torch.autograd.grad(loss.sum(), x)
        return loss.detach(), grad.detach()

    shape = (-1,) + (1,) * (x0.dim() - 1)
    checkpoints = apgd_checkpoints(steps)
    x = _random_start(x0, eps, random_start, generator)
    loss, grad = loss_and_grad(x)
    best, best_loss, best_grad = x.clone(), loss.clone(), grad.clone()
    x_prev = x.clone()
    step_size = torch.full((x0.shape[0],), 2 * eps, device=x0.device, dtype=x0.dtype)
    successes = torch.zeros(x0.shape[0], device=x0.device)
    loss_at_checkpoint = best_loss.clone()
    halved_at_checkpoint = torch.zeros(x0.shape[0], dtype=torch.bool, device=x0.device)
    last_checkpoint = 0

    for k in range(steps):
        with torch.no_grad():
            z = _project(x + step_size.view(shape) * grad.sign(), x0, eps)
            if k > 0:
                z = _project(x + momentum * (z - x) + (1 - momentum) * (x - x_prev), x0, eps)
            x_prev, x = x, z
        new_loss, grad = loss_and_grad(x)
        with torch.no_grad():
            successes += (new_loss > loss).float()
            loss = new_loss
            improved = loss > best_loss
            best[improved] = x[improved]
            best_grad[improved] = grad[improved]
            best_loss = torch.where(improved, loss, best_loss)
            if k + 1 in checkpoints:
                stalled = successes < rho * (k + 1 - last_checkpoint)
                flat = ~halved_at_checkpoint & (best_loss <= loss_at_checkpoint)
                halve = stalled | flat
                step_size = torch.where(halve, step_size / 2, step_size)
                x[halve] = best[halve]
                x_prev[halve] = best[halve]
                grad[halve] = best_grad[halve]
                loss = torch.where(halve, best_loss, loss)
                successes.zero_()
                loss_at_checkpoint = best_loss.clone()
                halved_at_checkpoint = halve
                last_checkpoint = k + 1

    return best.detach()
