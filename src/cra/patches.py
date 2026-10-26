"""Patch threat models: a small square of the image that the attacker controls completely.

An L-infinity budget lets the attacker change every pixel a little. A patch lets them change
a few pixels arbitrarily, like a sticker on the object or a watermark in a corner. The
robust models here (TeCoA, FARE) are trained against L-infinity perturbations only, so a
patch is outside the threat model they defend against.

Two patch attacks are supported:
- an adversarial patch, optimized with the same attacks as the L-infinity case, and
- a typographic patch, which writes the attacker's caption into the square. CLIP is known
  to read text in images (Goh et al., 2021), and no optimization is needed.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch
import torchvision.transforms.functional as TF
from PIL import Image, ImageDraw, ImageFont


def patch_positions(
    query_ids: Sequence[int], size: int, image_size: int = 224, seed: int = 0
) -> list[tuple[int, int]]:
    """A fixed (top, left) corner per query, so every model sees the patch in the same place."""
    positions = []
    for query_id in query_ids:
        rng = np.random.default_rng([seed, int(query_id), size])
        top, left = rng.integers(0, image_size - size + 1, size=2)
        positions.append((int(top), int(left)))
    return positions


def patch_mask(
    positions: Sequence[tuple[int, int]], size: int, image_size: int = 224, device=None
) -> torch.Tensor:
    """[B, 1, H, W] mask that is 1 inside each image's patch and 0 elsewhere."""
    mask = torch.zeros(len(positions), 1, image_size, image_size, device=device)
    for i, (top, left) in enumerate(positions):
        mask[i, :, top : top + size, left : left + size] = 1
    return mask


def apply_patch(images: torch.Tensor, patch: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Images with the pixels under `mask` replaced by `patch` (same shape as `images`)."""
    return images * (1 - mask) + patch * mask


def _wrap(text: str, font: ImageFont.FreeTypeFont, width: int) -> list[str]:
    """Greedy word wrap by measured width; a word longer than a line gets a line of its own."""
    lines: list[str] = []
    for word in text.split():
        if lines and font.getlength(f"{lines[-1]} {word}") <= width:
            lines[-1] = f"{lines[-1]} {word}"
        else:
            lines.append(word)
    return lines or [""]


def render_text(text: str, size: int, min_font: int = 6, max_font: int = 32) -> torch.Tensor:
    """[3, size, size] black text on white, wrapped, in the largest font size that fits.

    If even `min_font` does not fit, the text is drawn at `min_font` and clipped.
    """
    margin = 1
    for font_size in range(max_font, min_font - 1, -1):
        font = ImageFont.load_default(size=font_size)
        lines = _wrap(text, font, size - 2 * margin)
        line_height = font_size + 1
        fits_width = max(font.getlength(line) for line in lines) <= size - 2 * margin
        if fits_width and line_height * len(lines) <= size - 2 * margin:
            break
    canvas = Image.new("RGB", (size, size), "white")
    draw = ImageDraw.Draw(canvas)
    top = max(margin, (size - line_height * len(lines)) // 2)
    for i, line in enumerate(lines):
        draw.text((margin, top + i * line_height), line, fill="black", font=font)
    return TF.to_tensor(canvas)


def typographic(
    images: torch.Tensor,
    texts: Sequence[str],
    positions: Sequence[tuple[int, int]],
    size: int,
) -> torch.Tensor:
    """Write each text into its image's patch."""
    out = images.clone()
    for i, (text, (top, left)) in enumerate(zip(texts, positions, strict=True)):
        out[i, :, top : top + size, left : left + size] = render_text(text, size).to(out)
    return out
