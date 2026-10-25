"""Input-transformation defenses.

JPEG compression is not differentiable, so an attacker that knows about it uses the
straight-through (BPDA) approximation of Athalye et al. (ICML 2018): real JPEG on the
forward pass, identity on the backward pass. Evaluating JPEG only against attacks that
ignore it measures transfer, not robustness.
"""

from __future__ import annotations

import torch
from torchvision.io import decode_jpeg, encode_jpeg


def jpeg(images: torch.Tensor, quality: int) -> torch.Tensor:
    """Round-trip each image in a [B, 3, H, W] batch in [0, 1] through JPEG at `quality`."""
    as_uint8 = (images.detach().clamp(0, 1) * 255).round().to(torch.uint8).cpu()
    decoded = [decode_jpeg(encode_jpeg(image, quality=quality)) for image in as_uint8]
    return torch.stack(decoded).to(images.device, images.dtype) / 255


class _JpegStraightThrough(torch.autograd.Function):
    @staticmethod
    def forward(ctx, images: torch.Tensor, quality: int) -> torch.Tensor:
        return jpeg(images, quality)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> tuple[torch.Tensor, None]:
        return grad_output, None


def jpeg_straight_through(images: torch.Tensor, quality: int) -> torch.Tensor:
    return _JpegStraightThrough.apply(images, quality)
